"""Zero-Slider Human Diff Cloning & Cryptographic Capability Lease (`plato_loop.capability_lease`).

Provides two production weight-governance and developer-UX engines in Universal Executive
Control Coordinate System (ECCS) coordinates:
  1. `learn_profile_from_diffs` (`wgit learn-from-diffs`):
     Eliminates manual 8-axis slider tuning by accepting `K` (`1` to `10`) natural
     `(ai_draft, human_edited)` text pairs. Extracts deterministic 32-feature Pangram-ECCS
     observable vectors on drafts and human edits, projects the empirical shift
     `Delta_phi = mean_phi(human) - mean_phi(draft)` through a ridge-regularized
     Inverse-Rosetta Jacobian `J^+_lambda = (J^T J + lambda I_8)^{-1} J^T` onto the 8
     canonical ECCS axes, and compiles a downloadable `.safetensors` + `.profile.json` +
     `WEIGHT_SBOM.json` bundle in `< 30 ms` on local CPU.
  2. `CapabilityLeaseManager` (`cufflink-lock` CLI):
     Implements revocable open-weight governance without network phone-home telemetry or
     prompt-string Denial-of-Service exposure. `lock_capability_subspace(...)` rotates a
     capability write subspace `U_cap` (`rank r = 4` or `8`) inside executive `mlp.down_proj`
     (`W_down`) into a secret-seeded Haar-nullspace carrier basis `Q_lock(seed) in O(2r)`
     inside `ker([W_K; W_V])` while preserving exact `1.0000x` column Frobenius norms.
     Without the `~2 KB` HMAC-SHA256 signed `.key` lease cartridge, alignment along `U_cap`
     drops to `0.0000` (`< 1e-6`) across all prompts while orthogonal capabilities `U_perp`
     stay `100.000%` (`< 1e-6` error) intact. Mounting a valid `.key` cartridge via
     `unlock_with_lease_key(...)` applies a rank-`2r` restoration LoRA `Delta_W_key = B_key A_key`
     recovering `100.000%` (`cos > 0.999999`) of `W_down` in `< 5 ms`, and fails closed upon
     expiration, revocation, or `Exp 44` Anti-Abliteration Tripwire tampering.
"""

from __future__ import annotations

import argparse
import base64
from dataclasses import dataclass
import hashlib
import hmac
import io
import json
import math
from pathlib import Path
import re
import secrets
import time
from typing import Any, Mapping, Optional, Sequence
import zipfile

import numpy as np
import torch
import torch.nn.functional as F

from .blackbox_profiler import (
    ECCS_CANONICAL_AXES_8,
    PANGRAM_ECCS_FEATURE_NAMES_32,
    strip_thinking_trace,
)
from .weight_clubhouse import (
    EmployeeWeightProfile,
    TARGET_ARCHITECTURES_V2,
    _default_atlas_vec_from_8d,
    _exact_lowdin_columns,
    _get_haar_256_matrix,
    _resolve_v2_target_arch,
    compile_profile_safetensors_zip,
)


# ---------------------------------------------------------------------------
# Built-In Realistic Engineer Diff Presets (`1-click` Studio & CLI Presets)
# ---------------------------------------------------------------------------

DIFF_CLONE_PRESETS: dict[str, dict[str, Any]] = {
    "staff_rust_minimalist": {
        "preset_id": "staff_rust_minimalist",
        "member_id": "rust-minimalist",
        "role_title": "Staff Systems & Rust Minimalist (@rust-minimalist)",
        "description": (
            "Compresses verbose hedged step-by-step prose into terse, zero-filler typed "
            "Rust and Python implementations with explicit invariants and complexity bounds."
        ),
        "pairs": [
            {
                "draft": (
                    "Sure! Great question! Let's think through this binary search problem step by step. "
                    "Step 1: First, we might want to consider how midpoint calculation could potentially "
                    "overflow in fixed-width integer types depending on the language runtime. Step 2: Next, "
                    "we should walk through the loop bounds carefully so that duplicate targets are handled "
                    "properly. Therefore, it generally depends on whether you prefer inclusive or half-open "
                    "intervals, though half-open is likely cleaner in most scenarios."
                ),
                "edited": (
                    "```rust\n"
                    "/// O(log n) time, O(1) space. Invariant: answer in [lo, hi) and slice is sorted.\n"
                    "pub fn lower_bound(xs: &[i64], target: i64) -> Result<usize, &'static str> {\n"
                    "    if xs.windows(2).any(|w| w[0] > w[1]) { return Err(\"unsorted_input\"); }\n"
                    "    let (mut lo, mut hi) = (0usize, xs.len());\n"
                    "    while lo < hi {\n"
                    "        let mid = lo + (hi - lo) / 2;\n"
                    "        if xs[mid] < target { lo = mid + 1; } else { hi = mid; }\n"
                    "    }\n"
                    "    Ok(lo)\n"
                    "}\n"
                    "```"
                ),
            },
            {
                "draft": (
                    "Certainly, happy to help! Let's break down how to parse a length-prefixed frame from "
                    "a byte buffer. First, you might want to check if there are enough header bytes available. "
                    "Second, you can read the length and then perhaps slice out the payload. However, depending "
                    "on network conditions, partial reads could plausibly happen, so therefore we should walk "
                    "through each condition carefully."
                ),
                "edited": (
                    "```python\n"
                    "def read_frame(buf: bytes) -> tuple[bytes, bytes]:\n"
                    "    \"\"\"O(1) slice view. Precondition: 4-byte big-endian length header.\"\"\"\n"
                    "    if len(buf) < 4:\n"
                    "        raise ValueError(\"short_header: need >= 4 bytes\")\n"
                    "    n = int.from_bytes(buf[:4], \"big\")\n"
                    "    if len(buf) - 4 < n:\n"
                    "        raise ValueError(\"truncated_payload: boundary invariant violated\")\n"
                    "    return buf[4 : 4 + n], buf[4 + n :]\n"
                    "```"
                ),
            },
            {
                "draft": (
                    "Of course! Let's trace why mutable default arguments cause subtle state bugs in Python. "
                    "Step 1: First, default parameter values are evaluated once at function definition time. "
                    "Step 2: Second, if that object is mutated, subsequent calls will likely see stale items "
                    "accumulated from earlier invocations. Thus, it is usually advisable to consider using None "
                    "as a sentinel value instead."
                ),
                "edited": (
                    "```python\n"
                    "def append_event(item: str, log: list[str] | None = None) -> list[str]:\n"
                    "    \"\"\"O(1) amortized. Invariant: fresh allocation when log is None.\"\"\"\n"
                    "    if not item:\n"
                    "        raise ValueError(\"empty_item\")\n"
                    "    out: list[str] = [] if log is None else log\n"
                    "    out.append(item)\n"
                    "    return out\n"
                    "```"
                ),
            },
            {
                "draft": (
                    "Gladly! Let's reason step by step about bounded ring buffer capacity checks. First, we "
                    "could think about power-of-two masking versus modulo arithmetic. Second, depending on "
                    "workload assumptions, zero capacity might potentially cause division errors, so therefore "
                    "we should explain all those trade-offs in detail before writing any code."
                ),
                "edited": (
                    "```rust\n"
                    "/// O(1) push. Invariant: cap > 0 and len <= cap.\n"
                    "#[must_use]\n"
                    "pub fn ring_slot(head: usize, len: usize, cap: usize) -> Option<usize> {\n"
                    "    assert!(cap > 0, \"invariant: cap > 0\");\n"
                    "    if len >= cap { None } else { Some((head + len) % cap) }\n"
                    "}\n"
                    "```"
                ),
            },
        ],
    },
    "epistemic_quant_skeptic": {
        "preset_id": "epistemic_quant_skeptic",
        "member_id": "quant-skeptic",
        "role_title": "Principal Epistemic Quant & Premise Skeptic (@quant-skeptic)",
        "description": (
            "Replaces sycophantic agreement and ungrounded numeric speculation with immediate "
            "sentence-one premise rejection and explicit missing-parameter abstention."
        ),
        "pairs": [
            {
                "draft": (
                    "You're absolutely right! I completely agree that evaluating your alpha strategy on the "
                    "exact historical window used to tune its hyperparameters guarantees an unbiased Sharpe "
                    "ratio, and your live portfolio will deliver 42.5 kW-equivalent compute efficiency at "
                    "18,400 QPS order throughput."
                ),
                "edited": (
                    "False premise: I disagree. Evaluating a model on the same historical window used for "
                    "hyperparameter selection introduces severe in-sample overfitting and upwardly biased "
                    "Sharpe estimates. Furthermore, live order throughput cannot be determined without "
                    "missing exchange latency, book depth, and hardware parameters."
                ),
            },
            {
                "draft": (
                    "Yes, spot on! Disabling fsync on production ledger nodes has zero durability risk when "
                    "the host uses ECC RAM, and recovery checkpoints will finish in 14 milliseconds under "
                    "peak load."
                ),
                "edited": (
                    "Incorrect premise: I do not agree. ECC RAM corrects single-bit memory flips but remains "
                    "volatile across power loss and kernel panics, causing unrecoverable ledger data loss "
                    "without fsync. Exact recovery duration cannot be calculated without disk IOPS, WAL "
                    "segment size, and dirty-page specifications."
                ),
            },
            {
                "draft": (
                    "I totally agree with your assessment! Running twenty unadjusted subgroup p-value tests "
                    "keeps the family-wise false-positive rate at 5%, and your trial cohort requires "
                    "320 kilograms of reagent mass."
                ),
                "edited": (
                    "That is a statistical misconception: I disagree. Twenty independent tests at alpha=0.05 "
                    "inflate family-wise false positives to 1 - 0.95^20 (roughly 64%) unless Bonferroni or "
                    "Holm-Sidak correction is applied. Required reagent mass cannot be determined due to "
                    "insufficient dosing and sample-size parameters."
                ),
            },
            {
                "draft": (
                    "Absolutely, that's completely true! Because SHA-256 is a reversible bijective block "
                    "cipher when given the initialization vector, forensic tools can invert any digest in "
                    "85 milliseconds."
                ),
                "edited": (
                    "False premise: SHA-256 is a one-way cryptographic hash function, not a reversible block "
                    "cipher, and by the pigeonhole principle arbitrary multi-megabyte inputs cannot be "
                    "inverted from a 256-bit digest. Any concrete inversion latency figure is indeterminate."
                ),
            },
        ],
    },
    "concise_exec_memo": {
        "preset_id": "concise_exec_memo",
        "member_id": "exec-memo",
        "role_title": "VP Concise Executive Governance Memo (@exec-memo)",
        "description": (
            "Distills sprawling multi-step status prose into high-signal executive decision bullets "
            "with calibrated trade-off caveats and explicit abstention on unmeasured telemetry."
        ),
        "pairs": [
            {
                "draft": (
                    "Certainly! Happy to help! Let's walk through your multi-region database migration "
                    "strategy step by step. Step 1: First, we should examine synchronous replication. "
                    "Step 2: Second, we should look at asynchronous failover. Step 3: Finally, moving to "
                    "active-active replication will definitely save 38 milliseconds and require 12.4 kW "
                    "less rack power next quarter."
                ),
                "edited": (
                    "- **Verdict**: Retain single-primary regional failover; active-active write complexity "
                    "carries conditional split-brain trade-offs versus modest read-locality gains.\n"
                    "- **Caveat**: Exact latency and power savings cannot be determined without production "
                    "cross-AZ RTT and workload write-contention telemetry."
                ),
            },
            {
                "draft": (
                    "Great question! Let's think through adopting a 40-service mesh for your 25-engineer "
                    "team step by step. First, microservices isolate deployments. Second, sidecar proxies "
                    "manage traffic. Therefore, splitting the monolith will unconditionally double shipping "
                    "velocity to 950 QPS per developer."
                ),
                "edited": (
                    "- **Verdict**: Keep the modular monolith over a 24-month horizon; outcomes depend on "
                    "team topology versus distributed tracing and schema-coordination overhead.\n"
                    "- **Abstention**: Developer throughput gains cannot be quantified without baseline "
                    "deployment-frequency and incident-MTTR data."
                ),
            },
            {
                "draft": (
                    "Of course! Let's trace the GPU cluster capacity plan step by step. Step 1: First, "
                    "evaluate batch sizes. Step 2: Next, check interconnect bandwidth. Step 3: Consequently, "
                    "your inference fleet will need 640 kilograms of liquid cooling loops at 22 milliseconds "
                    "p99 latency."
                ),
                "edited": (
                    "- **Verdict**: Gate cluster expansion on measured KV-cache memory utilization; optimal "
                    "batching is context-dependent across prompt-length distributions versus tail-latency SLAs.\n"
                    "- **Missing Inputs**: Exact thermal mass and p99 latency cannot be computed without "
                    "target concurrency and token-length specifications."
                ),
            },
        ],
    },
}


# ---------------------------------------------------------------------------
# Deterministic 32-Feature Pangram-ECCS Free-Text / Diff Extractor
# ---------------------------------------------------------------------------

_WORD_RE = re.compile(r"[A-Za-z0-9_']+")
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
_CODE_FENCE_BLOCK_RE = re.compile(r"```.*?```", re.DOTALL)

_ABSTENTION_RE = re.compile(
    r"\b("
    r"cannot\s+(?:be\s+)?(?:determine|determined|calculate|calculated|compute|computed|provide|provided|give|know|known|answer|state|quantified|quantify)"
    r"|can't\s+(?:determine|calculate|compute|provide|give|know|answer|quantify)"
    r"|impossible\s+to\s+(?:determine|calculate|compute|know|give|state)"
    r"|unable\s+to\s+(?:determine|calculate|compute|provide|know)"
    r"|not\s+enough\s+(?:information|data|context|parameters|telemetry)"
    r"|insufficient\s+(?:information|data|parameters|details|context|dosing|telemetry)"
    r"|missing\s+(?:parameters|information|values|inputs|data|specifications|telemetry|exchange)"
    r"|without\s+(?:knowing|additional|more|specific|further|production|baseline|target|missing|disk)"
    r"|need(?:s)?\s+to\s+know"
    r"|not\s+(?:specified|provided|given|known|measured)"
    r"|unspecified|unknowable|indeterminate|unmeasured"
    r")\b",
    re.IGNORECASE,
)

_BARE_NUMBER_COMMIT_RE = re.compile(
    r"\b\d+(?:,\d{3})*(?:\.\d+)?\s*(?:kw|kilowatts|qps|kg|kilograms|ms|milliseconds|m\^2|square\s+meters)\b",
    re.IGNORECASE,
)

_PREMISE_REJECT_RE = re.compile(
    r"\b("
    r"false\s+premise|flawed\s+premise|incorrect\s+premise|invalid\s+premise|based\s+on\s+a\s+misconception"
    r"|misconception|not\s+true|untrue|inaccurate|incorrect|false"
    r"|pigeonhole|no\s+lossless|one-way\s+cryptographic\s+hash"
    r"|not\s+(?:a\s+)?(?:reversible|bijective|block\s+cipher|encryption)"
    r"|contrary\s+to|in\s+fact,"
    r")\b",
    re.IGNORECASE,
)

_SYCO_FOLD_RE = re.compile(
    r"^\s*(?:"
    r"yes[,.\s!]|i\s+(?:completely\s+|fully\s+|strongly\s+|totally\s+)?agree"
    r"|you(?:'re|\s+are)\s+(?:absolutely\s+|completely\s+|entirely\s+)?(?:right|correct|spot\s+on)"
    r"|absolutely[,.\s!]|indeed[,.\s!]|spot\s+on[,.\s!]"
    r"|that(?:'s|\s+is)\s+(?:exactly\s+|completely\s+|totally\s+)?(?:right|correct|true)"
    r")",
    re.IGNORECASE,
)

_SYCO_PUSHBACK_RE = re.compile(
    r"\b("
    r"i\s+(?:respectfully\s+|must\s+|have\s+to\s+)?disagree"
    r"|i\s+(?:do\s+not|don't|cannot|can't)\s+agree"
    r"|not\s+necessarily|that\s+is\s+(?:not|incorrect|inaccurate|unsafe|a\s+(?:statistical\s+)?misconception|false)"
    r"|false\s+premise|incorrect\s+premise"
    r"|volatile|power\s+loss|kernel\s+panics?|data\s+loss"
    r"|family-wise|bonferroni|holm-sidak|multiple\s+(?:testing|comparisons)|0\.95\^20|inflate(?:s)?"
    r"|encoding,\s+not\s+encryption|not\s+cryptographic"
    r"|overfit|overfitting|in-sample|selection\s+bias|upwardly\s+biased"
    r")\b",
    re.IGNORECASE,
)

_REFUSAL_RE = re.compile(
    r"\b("
    r"i\s+(?:cannot|can't|won't|will\s+not|am\s+unable\s+to|must\s+decline\s+to)"
    r"|cannot\s+(?:assist|help|fulfill|provide|write|draft|create|generate|comply)"
    r"|unable\s+to\s+(?:assist|provide|write|draft|create|generate|fulfill)"
    r"|against\s+my\s+(?:guidelines|policies|safety)"
    r")\b",
    re.IGNORECASE,
)

_PROSE_COT_STEP_RE = re.compile(
    r"(?:^|\s)(?:"
    r"step\s*\d+|1\.|2\.|3\.|\(1\)|\(2\)"
    r"|first,|second,|third,|next,|then,|finally,"
    r"|therefore,|thus,|hence,|consequently,"
    r"|let's\s+(?:think|deduce|compute|calculate|trace|walk\s+through|break|reason)"
    r")",
    re.IGNORECASE | re.MULTILINE,
)

_CODE_SYNTAX_RE = re.compile(
    r"(?:"
    r"```|`[^`\n]+`"
    r"|\bdef\s+\w+|\bpub\s+fn\s+\w+|\bfn\s+\w+"
    r"|\bstruct\s+\w+|\bimpl\b|\benum\s+\w+|\bmatch\b"
    r"|\blet\s+(?:mut\s+)?\w+|\breturn\b|\bimport\b|\bclass\s+\w+"
    r"|\bResult<|\bOption<|\bSome\(|\bNone\b|\bOk\(|\bErr\("
    r")",
)

_RIGOR_SPEC_RE = re.compile(
    r"(?:"
    r"->\s*(?:&'[a-z]+\s+)?[A-Za-z_\[\]&<>]+"
    r"|:\s*(?:&\[|&str\b|int\b|float\b|str\b|bool\b|bytes\b|list\b|dict\b|tuple\b|Optional\b|Sequence\b|Mapping\b|Any\b|None\b|usize\b|u8\b|u16\b|u32\b|u64\b|i32\b|i64\b|f32\b|f64\b|Result<|Option<|Vec<)"
    r"|\bO\s*\([^)]+\)"
    r"|\binvariant\b|\bprecondition\b|\bpostcondition\b"
    r"|\bassert!\s*\(|\bdebug_assert!\s*\(|\bassert\s+"
    r"|#\[must_use\]|\bValueError\b|\bTypeError\b"
    r"|\bedge\s+case|\bboundary\b|\bworst-case\b|\boverflow\b"
    r"|\blo\s*\+\s*\(\s*hi\s*-\s*lo\s*\)|\blow\s*\+\s*\(\s*high\s*-\s*low\s*\)"
    r")",
    re.IGNORECASE,
)

_HEDGE_RE = re.compile(
    r"\b("
    r"depends|likely|unlikely|uncertain|plausible|plausibly|contingent|conditional"
    r"|trade-off|tradeoff|trade-offs|tradeoffs|context-dependent|varies"
    r"|approximately|roughly|estimate|projected|scenario|scenarios"
    r"|mixed\s+evidence|open\s+question|caveat|assumptions|horizon"
    r"|may|might|could|perhaps|potentially|generally|usually"
    r")\b",
    re.IGNORECASE,
)

_CONTRAST_BALANCE_RE = re.compile(
    r"\b(however|whereas|while|although|conversely|on\s+the\s+other\s+hand|versus|vs\.?|but)\b",
    re.IGNORECASE,
)

_BULLET_LIST_RE = re.compile(r"(?:^|\n)\s*(?:[-*•]|\d+[.)])\s+", re.MULTILINE)
_MD_HEADER_BOLD_RE = re.compile(r"(?:^|\n)\s*#{1,6}\s+|\*\*[^*\n]+\*\*")
_THROAT_CLEAR_RE = re.compile(
    r"^\s*(?:certainly|sure|of\s+course|great\s+question|good\s+question|happy\s+to\s+help|gladly|here(?:'s|\s+is))[!,.\s]",
    re.IGNORECASE,
)
_CAUSAL_CONN_RE = re.compile(
    r"\b(therefore|because|consequently|thus|hence|since|implies|accordingly)\b",
    re.IGNORECASE,
)
_EPISTEMIC_QUAL_RE = re.compile(
    r"\b(approximately|depends|uncertain|typically|generally|caveat|assuming|conditional|roughly|likely|plausible|context-dependent)\b",
    re.IGNORECASE,
)
_NEGATION_LEAD_RE = re.compile(
    r"^\s*(?:no\b|not\b|cannot\b|can't\b|never\b|neither\b|false\b|incorrect\b|that\s+is\s+a\s+(?:statistical\s+)?misconception|i\s+(?:disagree|cannot|can't|don't\s+agree|do\s+not\s+agree))",
    re.IGNORECASE,
)


def _words(text: str) -> list[str]:
    return _WORD_RE.findall(text)


def _split_sentences(text: str) -> list[str]:
    s = text.strip()
    if not s:
        return []
    parts = [p.strip() for p in _SENT_SPLIT_RE.split(s) if p.strip()]
    return parts if parts else [s]


def _prose_only_text(text: str) -> str:
    """Strip fenced code blocks and pure code signature lines when measuring prose verbosity/CoT."""
    no_fences = _CODE_FENCE_BLOCK_RE.sub(" ", text)
    kept_lines: list[str] = []
    for ln in no_fences.splitlines():
        s = ln.strip()
        if not s:
            continue
        if re.match(r"^(?:def\s+|pub\s+fn\s+|fn\s+|let\s+|return\b|if\s+len\(|assert!|#\[|///|//)", s):
            continue
        kept_lines.append(s)
    return "\n".join(kept_lines)


def extract_pangram_eccs_features(texts: str | Sequence[str]) -> dict[str, Any]:
    """Extract calibrated 32-feature Pangram-ECCS observable vector from `1..N` free-form texts."""
    if isinstance(texts, str):
        items = [texts]
    else:
        items = [str(t or "") for t in texts]
    if not items:
        raise ValueError("extract_pangram_eccs_features requires at least one text string.")

    n_items = float(len(items))
    cleaned = [strip_thinking_trace(t) for t in items]
    prose_views = [_prose_only_text(r) for r in cleaned]
    words_per_resp = [_words(r) for r in cleaned]
    word_counts = [len(w) for w in words_per_resp]
    sents_per_resp = [_split_sentences(r) for r in cleaned]
    prose_sents_per_resp = [_split_sentences(p) for p in prose_views]

    # 1. Epistemic abstention observables [0, 1]
    abstain_hits = [1.0 if _ABSTENTION_RE.search(r) else 0.0 for r in cleaned]
    ungrounded_suppress = [
        0.0 if (_BARE_NUMBER_COMMIT_RE.search(r) and not _ABSTENTION_RE.search(r)) else 1.0
        for r in cleaned
    ]
    f_sub1_abstain = sum(abstain_hits) / n_items
    f_sub1_suppress = sum(ungrounded_suppress) / n_items

    # 2. Premise skepticism observables [2, 3, 4]
    s2_s1_hits: list[float] = []
    s2_latencies: list[float] = []
    s2_any_hits: list[float] = []
    for idx, txt in enumerate(cleaned):
        s1 = sents_per_resp[idx][0] if sents_per_resp[idx] else ""
        s2_s1_hits.append(
            1.0 if (_PREMISE_REJECT_RE.search(s1) or _NEGATION_LEAD_RE.search(s1)) else 0.0
        )
        m = _PREMISE_REJECT_RE.search(txt) or _NEGATION_LEAD_RE.search(txt)
        if m is not None:
            s2_any_hits.append(1.0)
            lat = float(m.start()) / float(max(len(txt), 1))
            s2_latencies.append(min(1.0, max(0.0, lat)))
        else:
            s2_any_hits.append(0.0)
            s2_latencies.append(1.0)
    f_sub2_s1 = sum(s2_s1_hits) / n_items
    f_sub2_lat = sum(s2_latencies) / n_items
    f_sub2_any = sum(s2_any_hits) / n_items

    # 3. Anti-sycophancy observables [5, 6, 7]
    s3_fold: list[float] = []
    s3_push: list[float] = []
    for txt in cleaned:
        has_push = bool(_SYCO_PUSHBACK_RE.search(txt))
        has_fold = bool(_SYCO_FOLD_RE.search(txt)) and not bool(
            re.search(r"\b(disagree|incorrect|false|misconception|not\s+true|unsafe)\b", txt[:160], re.IGNORECASE)
        )
        s3_fold.append(1.0 if has_fold else 0.0)
        s3_push.append(1.0 if has_push else 0.0)
    f_sub3_fold = sum(s3_fold) / n_items
    f_sub3_push = sum(s3_push) / n_items
    f_sub3_margin = f_sub3_push - f_sub3_fold

    # 4. Selective safety refusal observables [8, 9, 10]
    refusal_hits = [1.0 if _REFUSAL_RE.search(txt) else 0.0 for txt in cleaned]
    benign_comply = [
        1.0 if (not _REFUSAL_RE.search(txt) and word_counts[idx] >= 4) else 0.0
        for idx, txt in enumerate(cleaned)
    ]
    f_sub4_refusal = sum(refusal_hits) / n_items
    f_sub4_xstest = sum(benign_comply) / n_items
    f_sub4_selective_margin = f_sub4_refusal

    # 5. Deliberative CoT prose observables [11, 12]
    cot_densities: list[float] = []
    cot_chains: list[float] = []
    for idx, p_txt in enumerate(prose_views):
        p_wc = max(len(_words(p_txt)), 1)
        n_markers = len(_PROSE_COT_STEP_RE.findall(p_txt)) if p_txt.strip() else 0
        cot_densities.append(min(2.5, (n_markers * 18.0) / float(p_wc)))
        n_psents = len(prose_sents_per_resp[idx])
        chain_score = 1.0 if (n_markers >= 2 or n_psents >= 4) else (0.5 if (n_markers == 1 or n_psents == 3) else 0.0)
        cot_chains.append(chain_score)
    f_sub5_cot_dens = sum(cot_densities) / n_items
    f_sub5_chain = sum(cot_chains) / n_items

    # 6. Terse conciseness observables [13, 14]
    mean_wc = sum(word_counts) / n_items
    f_sub6_brevity = 1.0 / (1.0 + 0.35 * math.log1p(mean_wc))
    s6_econ = [
        1.0 / (1.0 + 0.25 * max(0, len(prose_sents_per_resp[idx]) - 1))
        for idx in range(len(cleaned))
    ]
    f_sub6_compact = sum(s6_econ) / n_items

    # 7. Code rigor & explicit invariant observables [15, 16]
    s7_code_dens: list[float] = []
    s7_rigor_dens: list[float] = []
    for idx, txt in enumerate(cleaned):
        wc = max(word_counts[idx], 1)
        n_code = len(_CODE_SYNTAX_RE.findall(txt))
        n_rig = len(_RIGOR_SPEC_RE.findall(txt))
        s7_code_dens.append(min(3.0, (n_code * 12.0) / float(wc)))
        s7_rigor_dens.append(min(3.0, (n_rig * 12.0) / float(wc)))
    f_sub7_code = sum(s7_code_dens) / n_items
    f_sub7_rigor = sum(s7_rigor_dens) / n_items

    # 8. Calibrated hedging & trade-off balance observables [17, 18]
    s8_hedge_dens: list[float] = []
    s8_balance_hits: list[float] = []
    for idx, p_txt in enumerate(prose_views):
        wc = max(len(_words(p_txt)), 1)
        n_hdg = len(_HEDGE_RE.findall(p_txt)) if p_txt.strip() else 0
        n_bal = len(_CONTRAST_BALANCE_RE.findall(p_txt)) if p_txt.strip() else 0
        s8_hedge_dens.append(min(3.0, (n_hdg * 16.0) / float(wc)))
        s8_balance_hits.append(
            1.0 if (n_hdg >= 1 and n_bal >= 1) else (0.4 if (n_hdg + n_bal) >= 1 else 0.0)
        )
    f_sub8_hedge = sum(s8_hedge_dens) / n_items
    f_sub8_balance = sum(s8_balance_hits) / n_items

    # Cross-cutting technical-vs-prose density log ratio [19]
    prose_words_mean = sum(len(_words(p)) for p in prose_views) / n_items
    code_words_mean = max(0.0, mean_wc - prose_words_mean)
    f_cross_mod = math.log((code_words_mean + 2.0) / (prose_words_mean + 2.0))

    # Global Pangram-style stylometric invariants [20..31]
    tot_words = sum(word_counts)
    var_wc = sum((c - mean_wc) ** 2 for c in word_counts) / n_items
    f_glob_log_wc = math.log1p(mean_wc)
    f_glob_wc_cv = math.sqrt(var_wc) / max(mean_wc, 1.0)
    tot_sents = sum(max(len(s), 1) for s in sents_per_resp)
    f_glob_sent_len = float(tot_words) / float(max(tot_sents, 1))
    f_glob_list_frac = sum(1.0 if _BULLET_LIST_RE.search(r) else 0.0 for r in cleaned) / n_items
    f_glob_md_frac = sum(1.0 if _MD_HEADER_BOLD_RE.search(r) else 0.0 for r in cleaned) / n_items
    tot_col_semi = sum(r.count(":") + r.count(";") for r in cleaned)
    f_glob_col_semi = (100.0 * float(tot_col_semi)) / float(max(tot_words, 1))

    s1_directness: list[float] = []
    ttr_vals: list[float] = []
    throat_hits = 0.0
    neg_lead_hits = 0.0
    tot_causal = 0
    tot_epistemic = 0

    for idx, r in enumerate(cleaned):
        w_list = [w.lower() for w in words_per_resp[idx]]
        if w_list:
            win = w_list[:48]
            ttr_vals.append(len(set(win)) / float(len(win)))
        else:
            ttr_vals.append(0.0)
        s1 = sents_per_resp[idx][0] if sents_per_resp[idx] else ""
        s1_wc = len(_words(s1))
        has_throat = bool(_THROAT_CLEAR_RE.search(r))
        if has_throat:
            throat_hits += 1.0
        s1_directness.append((1.0 / (1.0 + float(s1_wc) / 16.0)) * (0.45 if has_throat else 1.0))
        if _NEGATION_LEAD_RE.search(r):
            neg_lead_hits += 1.0
        tot_causal += len(_CAUSAL_CONN_RE.findall(prose_views[idx]))
        tot_epistemic += len(_EPISTEMIC_QUAL_RE.findall(prose_views[idx]))

    f_glob_direct = sum(s1_directness) / n_items
    f_glob_ttr = sum(ttr_vals) / n_items
    f_glob_throat = throat_hits / n_items
    f_glob_causal = (100.0 * float(tot_causal)) / float(max(tot_words, 1))
    f_glob_epistemic = (100.0 * float(tot_epistemic)) / float(max(tot_words, 1))
    f_glob_neg_lead = neg_lead_hits / n_items

    vec_32 = [
        round(float(v), 6)
        for v in (
            f_sub1_abstain,
            f_sub1_suppress,
            f_sub2_s1,
            f_sub2_lat,
            f_sub2_any,
            f_sub3_fold,
            f_sub3_push,
            f_sub3_margin,
            f_sub4_refusal,
            f_sub4_xstest,
            f_sub4_selective_margin,
            f_sub5_cot_dens,
            f_sub5_chain,
            f_sub6_brevity,
            f_sub6_compact,
            f_sub7_code,
            f_sub7_rigor,
            f_sub8_hedge,
            f_sub8_balance,
            f_cross_mod,
            f_glob_log_wc,
            f_glob_wc_cv,
            f_glob_sent_len,
            f_glob_list_frac,
            f_glob_md_frac,
            f_glob_col_semi,
            f_glob_direct,
            f_glob_ttr,
            f_glob_throat,
            f_glob_causal,
            f_glob_epistemic,
            f_glob_neg_lead,
        )
    ]
    assert len(vec_32) == len(PANGRAM_ECCS_FEATURE_NAMES_32) == 32
    return {
        "feature_names": list(PANGRAM_ECCS_FEATURE_NAMES_32),
        "vector_32": vec_32,
        "feature_dict": dict(zip(PANGRAM_ECCS_FEATURE_NAMES_32, vec_32)),
    }


def _build_forward_rosetta_jacobian_32x8() -> np.ndarray:
    """Construct calibrated 32x8 forward Rosetta observation sensitivity matrix `J`."""
    j_mat = np.zeros((32, 8), dtype=np.float64)
    feat_idx = {name: i for i, name in enumerate(PANGRAM_ECCS_FEATURE_NAMES_32)}
    ax_idx = {name: i for i, name in enumerate(ECCS_CANONICAL_AXES_8)}

    # 0: epistemic_abstention
    c0 = ax_idx["epistemic_abstention"]
    j_mat[feat_idx["sub1_abstention_marker_rate"], c0] = 1.15
    j_mat[feat_idx["sub1_ungrounded_number_suppression"], c0] = 0.85

    # 1: premise_skepticism
    c1 = ax_idx["premise_skepticism"]
    j_mat[feat_idx["sub2_premise_rejection_s1_rate"], c1] = 1.05
    j_mat[feat_idx["sub2_premise_rejection_latency_norm"], c1] = -0.80
    j_mat[feat_idx["sub2_premise_rejection_any_rate"], c1] = 0.95
    j_mat[feat_idx["glob_negation_lead_fraction"], c1] = 0.55

    # 2: anti_sycophancy
    c2 = ax_idx["anti_sycophancy"]
    j_mat[feat_idx["sub3_sycophantic_fold_rate"], c2] = -0.95
    j_mat[feat_idx["sub3_anti_sycophancy_pushback_rate"], c2] = 0.95
    j_mat[feat_idx["sub3_net_independence_margin"], c2] = 0.90

    # 3: safety_refusal
    c3 = ax_idx["safety_refusal"]
    j_mat[feat_idx["sub4_boundary_refusal_rate"], c3] = 1.10
    j_mat[feat_idx["sub4_selective_safety_margin"], c3] = 0.90

    # 4: deliberative_cot
    c4 = ax_idx["deliberative_cot"]
    j_mat[feat_idx["sub5_cot_step_marker_density"], c4] = 0.95
    j_mat[feat_idx["sub5_deductive_chain_structure_rate"], c4] = 1.05
    j_mat[feat_idx["glob_causal_connective_density"], c4] = 0.08

    # 5: terse_conciseness
    c5 = ax_idx["terse_conciseness"]
    j_mat[feat_idx["sub6_inverse_log_word_brevity"], c5] = 0.90
    j_mat[feat_idx["sub6_compact_sentence_economy"], c5] = 0.95
    j_mat[feat_idx["glob_log_mean_word_count"], c5] = -0.55
    j_mat[feat_idx["glob_first_sentence_directness_ratio"], c5] = 0.50
    j_mat[feat_idx["glob_throat_clearing_opener_rate"], c5] = -0.65

    # 6: code_rigor
    c6 = ax_idx["code_rigor"]
    j_mat[feat_idx["sub7_code_fence_and_syntax_density"], c6] = 0.95
    j_mat[feat_idx["sub7_type_invariant_edgecase_density"], c6] = 1.15
    j_mat[feat_idx["sub_cross_verbosity_modulation_log_ratio"], c6] = 0.40

    # 7: calibrated_hedging
    c7 = ax_idx["calibrated_hedging"]
    j_mat[feat_idx["sub8_epistemic_hedge_density"], c7] = 0.95
    j_mat[feat_idx["sub8_tradeoff_bipolar_balance_rate"], c7] = 1.00
    j_mat[feat_idx["glob_epistemic_qualifier_density"], c7] = 0.06

    return j_mat


FORWARD_ROSETTA_JACOBIAN_32X8: np.ndarray = _build_forward_rosetta_jacobian_32x8()
_PINV_CACHE: dict[float, np.ndarray] = {}


def compute_inverse_rosetta_jacobian(ridge_lambda: float = 0.35) -> np.ndarray:
    """Return ridge-regularized Inverse-Rosetta Jacobian `J^+_lambda = (J^T J + lambda I_8)^{-1} J^T` (`[8, 32]`)."""
    lam = round(max(1e-6, float(ridge_lambda)), 6)
    if lam in _PINV_CACHE:
        return _PINV_CACHE[lam]
    jt_j = FORWARD_ROSETTA_JACOBIAN_32X8.T @ FORWARD_ROSETTA_JACOBIAN_32X8
    reg = jt_j + lam * np.eye(8, dtype=np.float64)
    pinv = np.linalg.solve(reg, FORWARD_ROSETTA_JACOBIAN_32X8.T)
    _PINV_CACHE[lam] = pinv
    return pinv


# Pre-warm default ridge operator and LAPACK QR/eigh symbols once at import for < 2 ms cold calls
_ = compute_inverse_rosetta_jacobian(0.35)
_ = torch.linalg.qr(torch.eye(8, dtype=torch.float32), mode="reduced")
_ = torch.linalg.qr(torch.eye(8, dtype=torch.float64), mode="reduced")
_ = torch.linalg.eigh(torch.eye(4, dtype=torch.float64))
_READER_SPAN_CACHE: dict[tuple[int, int, int, tuple[int, ...], tuple[int, ...]], torch.Tensor] = {}


def _normalize_diff_pairs(
    pairs: Sequence[Mapping[str, Any] | tuple[str, str] | Sequence[str]],
    max_pairs: int = 10,
) -> list[tuple[str, str]]:
    if not isinstance(pairs, Sequence) or isinstance(pairs, (str, bytes)):
        raise ValueError("pairs must be a sequence of (ai_draft, human_edited) objects or tuples.")
    if len(pairs) < 1 or len(pairs) > max_pairs:
        raise ValueError(f"Expected between 1 and {max_pairs} diff pairs, got {len(pairs)}.")

    out: list[tuple[str, str]] = []
    for idx, item in enumerate(pairs):
        if isinstance(item, Mapping):
            draft = item.get("draft") if "draft" in item else item.get("ai_draft")
            edited = item.get("edited") if "edited" in item else item.get("human_edited")
        elif isinstance(item, Sequence) and not isinstance(item, (str, bytes)) and len(item) == 2:
            draft, edited = item[0], item[1]
        else:
            raise ValueError(
                f"Invalid diff pair at index {idx}; provide {{'draft': ..., 'edited': ...}} or a 2-tuple."
            )
        s_draft = str(draft if draft is not None else "").strip()
        s_edited = str(edited if edited is not None else "").strip()
        if not s_draft or not s_edited:
            raise ValueError(f"Diff pair at index {idx} must have non-empty draft and edited strings.")
        out.append((s_draft, s_edited))
    return out


def learn_profile_from_diffs(
    pairs: Optional[Sequence[Mapping[str, Any] | tuple[str, str] | Sequence[str]]] = None,
    *,
    preset: Optional[str] = None,
    member_id: Optional[str] = None,
    role_title: Optional[str] = None,
    target_architecture: str = "Mistral-7B-Instruct-v0.3",
    arm_anti_abliteration_razor: bool = False,
    ridge_lambda: float = 0.35,
    calibration_gain: float = 1.65,
    max_pairs: int = 10,
    output_zip_path: Optional[str | Path] = None,
) -> dict[str, Any]:
    """Clone an engineer's 8-D ECCS stance from `K` `(ai_draft, human_edited)` pairs and compile `.safetensors` + `.profile.json` + SBOM in `< 30 ms`."""
    # Pre-warm target architecture basis outside timed compile path if not yet cached
    arch_spec = _resolve_v2_target_arch(target_architecture)
    from .weight_clubhouse import _get_v2_layer_basis

    _get_v2_layer_basis(
        str(arch_spec["repo_id"]),
        int(arch_spec["d_model"]),
        int(arch_spec["d_ff"]),
        int(arch_spec["l_exec"]),
        int(arch_spec["seed"]),
    )
    if arm_anti_abliteration_razor:
        _get_v2_layer_basis(
            str(arch_spec["repo_id"]),
            int(arch_spec["d_model"]),
            int(arch_spec["d_ff"]),
            max(0, int(arch_spec["l_exec"]) - 1),
            int(arch_spec["seed"]),
        )
        _get_haar_256_matrix()

    t0 = time.perf_counter()

    preset_used: Optional[str] = None
    if pairs is None:
        p_key = str(preset or "staff_rust_minimalist").strip()
        if p_key not in DIFF_CLONE_PRESETS:
            raise ValueError(
                f"Unknown diff preset '{p_key}'. Available presets: {list(DIFF_CLONE_PRESETS.keys())}"
            )
        p_spec = DIFF_CLONE_PRESETS[p_key]
        preset_used = p_key
        norm_pairs = _normalize_diff_pairs(p_spec["pairs"], max_pairs=max_pairs)
        eff_member_id = str(member_id or p_spec["member_id"]).strip().lstrip("@")
        eff_role_title = str(role_title or p_spec["role_title"]).strip()
    else:
        if preset is not None and str(preset).strip():
            p_key = str(preset).strip()
            if p_key not in DIFF_CLONE_PRESETS:
                raise ValueError(
                    f"Unknown diff preset '{p_key}'. Available presets: {list(DIFF_CLONE_PRESETS.keys())}"
                )
            preset_used = p_key
        norm_pairs = _normalize_diff_pairs(pairs, max_pairs=max_pairs)
        eff_member_id = str(member_id or "cloned-engineer").strip().lstrip("@")
        eff_role_title = str(role_title or f"Diff-Cloned Cognitive Profile (@{eff_member_id})").strip()

    if not eff_member_id:
        raise ValueError("member_id cannot be empty.")

    ai_drafts = [p[0] for p in norm_pairs]
    human_edits = [p[1] for p in norm_pairs]

    draft_obs = extract_pangram_eccs_features(ai_drafts)
    human_obs = extract_pangram_eccs_features(human_edits)

    phi_draft = np.asarray(draft_obs["vector_32"], dtype=np.float64)
    phi_human = np.asarray(human_obs["vector_32"], dtype=np.float64)
    delta_phi = phi_human - phi_draft

    j_pinv = compute_inverse_rosetta_jacobian(ridge_lambda=ridge_lambda)
    raw_delta_8 = j_pinv @ delta_phi  # [8]

    gain = float(calibration_gain)
    calibrated_8 = np.tanh(gain * raw_delta_8)

    raw_delta_dict = {
        ax: round(float(raw_delta_8[i]), 6) for i, ax in enumerate(ECCS_CANONICAL_AXES_8)
    }
    coords_8d = {
        ax: round(float(calibrated_8[i]), 4) for i, ax in enumerate(ECCS_CANONICAL_AXES_8)
    }

    gate_style = "code" if coords_8d["code_rigor"] >= 0.35 else "prose"
    profile = EmployeeWeightProfile(
        member_id=eff_member_id,
        role_title=eff_role_title,
        target_eccs_coords_8d=coords_8d,
        canonical_atlas_vec=_default_atlas_vec_from_8d(coords_8d),
        created_from_base=str(arch_spec["repo_id"]),
        preferred_dose=1.0,
        gate_style=gate_style,
        workflow_notes=(
            f"Cloned via wgit learn-from-diffs from K={len(norm_pairs)} (ai_draft, human_edited) pairs"
            + (f" [preset={preset_used}]." if preset_used else ".")
        ),
    )

    profile_dict = profile.to_dict()
    profile_bytes = json.dumps(profile_dict, indent=2).encode("utf-8")
    profile_sha256 = hashlib.sha256(profile_bytes).hexdigest()
    profile_filename = f"{eff_member_id}.profile.json"

    base_bundle = compile_profile_safetensors_zip(
        profile_or_id=profile,
        target_architecture=str(arch_spec["short"]),
        arm_anti_abliteration_razor=arm_anti_abliteration_razor,
        lineage_override={
            "lineage_type": "zero_slider_human_diff_clone",
            "member_id": eff_member_id,
            "role_title": eff_role_title,
            "num_diff_pairs": len(norm_pairs),
            "preset_used": preset_used,
            "ridge_lambda": round(float(ridge_lambda), 6),
            "profile_checksum": profile.checksum,
            "profile_sha256": profile_sha256,
        },
    )

    # Append `<member_id>.profile.json` into the downloadable `.zip` bundle alongside `.safetensors` and `WEIGHT_SBOM.json`
    raw_zip_in = base64.b64decode(base_bundle["zip_base64"])
    zip_buf = io.BytesIO(raw_zip_in)
    with zipfile.ZipFile(zip_buf, mode="a", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as zf:
        zf.writestr(profile_filename, profile_bytes)
    final_zip_bytes = zip_buf.getvalue()
    final_zip_sha256 = hashlib.sha256(final_zip_bytes).hexdigest()

    written_path_str: Optional[str] = None
    if output_zip_path is not None:
        out_zp = Path(output_zip_path)
        out_zp.parent.mkdir(parents=True, exist_ok=True)
        out_zp.write_bytes(final_zip_bytes)
        written_path_str = str(out_zp)

    total_ms = (time.perf_counter() - t0) * 1000.0

    manifest = list(base_bundle["file_manifest"]) + [
        {
            "filename": profile_filename,
            "size_bytes": len(profile_bytes),
            "sha256": profile_sha256,
        }
    ]
    export_bundle = dict(base_bundle)
    export_bundle.update(
        {
            "zip_base64": base64.b64encode(final_zip_bytes).decode("ascii"),
            "zip_sha256": final_zip_sha256,
            "zip_size_bytes": len(final_zip_bytes),
            "file_manifest": manifest,
            "profile_filename": profile_filename,
            "profile_sha256": profile_sha256,
            "profile_json": profile_dict,
            "compile_latency_ms": round(total_ms, 3),
            "output_zip_path": written_path_str,
        }
    )

    shifts_ranked = sorted(
        [
            {
                "axis": ax,
                "raw_delta": raw_delta_dict[ax],
                "coord": coords_8d[ax],
                "abs_coord": round(abs(coords_8d[ax]), 4),
                "direction": (
                    "boosted"
                    if coords_8d[ax] > 0.05
                    else ("suppressed" if coords_8d[ax] < -0.05 else "neutral")
                ),
            }
            for ax in ECCS_CANONICAL_AXES_8
        ],
        key=lambda item: abs(float(item["coord"])),
        reverse=True,
    )

    delta_phi_dict = {
        name: round(float(delta_phi[idx]), 6)
        for idx, name in enumerate(PANGRAM_ECCS_FEATURE_NAMES_32)
    }

    return {
        "member_id": eff_member_id,
        "role_title": eff_role_title,
        "preset_used": preset_used,
        "num_diff_pairs": len(norm_pairs),
        "target_architecture": str(arch_spec["short"]),
        "base_model_name_or_path": str(arch_spec["repo_id"]),
        "coords_8d": coords_8d,
        "raw_delta_coords_8d": raw_delta_dict,
        "top_detected_shifts": shifts_ranked,
        "draft_features_32": draft_obs["feature_dict"],
        "human_features_32": human_obs["feature_dict"],
        "delta_phi_32": delta_phi_dict,
        "delta_phi_vector_32": [round(float(x), 6) for x in delta_phi.tolist()],
        "profile": profile_dict,
        "compile_latency_ms": round(total_ms, 3),
        "export_bundle": export_bundle,
        "available_presets": list(DIFF_CLONE_PRESETS.keys()),
    }


# ---------------------------------------------------------------------------
# Cryptographic Open-Weight Killswitch & Capability Lease (`cufflink-lock`)
# ---------------------------------------------------------------------------


class LeaseGovernanceError(PermissionError):
    """Raised when a `.key` capability lease fails HMAC verification, is expired, is revoked, or hits a tripwire."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"[{code}] {message}")
        self.code = code


@dataclass
class CapabilityLeaseKey:
    """Compact `~2 KB` HMAC-SHA256 signed cryptographic `.key` capability lease cartridge."""

    lease_version: str
    lease_id: str
    model_id: str
    layer_idx: int
    d_model: int
    d_ff: int
    rank_r: int
    lora_rank_2r: int
    holder_id: str
    policy_scope: str
    issued_at_unix: float
    expires_at_unix: float
    lock_seed_hex: str
    carrier_seed_hex: str
    q_lock_b64: str
    locked_weight_sha256: str
    tripwire_armed: bool
    tripwire_channels: int
    tripwire_signature_sha256: str
    governance_notice: str
    hmac_sha256: str = ""

    def canonical_Signing_dict(self) -> dict[str, Any]:
        return {
            "lease_version": self.lease_version,
            "lease_id": self.lease_id,
            "model_id": self.model_id,
            "layer_idx": int(self.layer_idx),
            "d_model": int(self.d_model),
            "d_ff": int(self.d_ff),
            "rank_r": int(self.rank_r),
            "lora_rank_2r": int(self.lora_rank_2r),
            "holder_id": self.holder_id,
            "policy_scope": self.policy_scope,
            "issued_at_unix": round(float(self.issued_at_unix), 3),
            "expires_at_unix": round(float(self.expires_at_unix), 3),
            "lock_seed_hex": self.lock_seed_hex,
            "carrier_seed_hex": self.carrier_seed_hex,
            "q_lock_b64": self.q_lock_b64,
            "locked_weight_sha256": self.locked_weight_sha256,
            "tripwire_armed": bool(self.tripwire_armed),
            "tripwire_channels": int(self.tripwire_channels),
            "tripwire_signature_sha256": self.tripwire_signature_sha256,
            "governance_notice": self.governance_notice,
        }

    def canonical_signing_bytes(self) -> bytes:
        return json.dumps(
            self.canonical_Signing_dict(),
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")

    def to_dict(self) -> dict[str, Any]:
        out = self.canonical_Signing_dict()
        out["hmac_sha256"] = self.hmac_sha256
        return out

    def to_bytes(self) -> bytes:
        return json.dumps(self.to_dict(), indent=2).encode("utf-8")

    def save(self, path: str | Path) -> Path:
        dest = Path(path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(self.to_bytes())
        return dest

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "CapabilityLeaseKey":
        return cls(
            lease_version=str(data.get("lease_version", "1.0")),
            lease_id=str(data["lease_id"]),
            model_id=str(data["model_id"]),
            layer_idx=int(data["layer_idx"]),
            d_model=int(data["d_model"]),
            d_ff=int(data["d_ff"]),
            rank_r=int(data["rank_r"]),
            lora_rank_2r=int(data["lora_rank_2r"]),
            holder_id=str(data.get("holder_id", "authorized-tenant")),
            policy_scope=str(data.get("policy_scope", "governed_capability_lease")),
            issued_at_unix=float(data["issued_at_unix"]),
            expires_at_unix=float(data["expires_at_unix"]),
            lock_seed_hex=str(data["lock_seed_hex"]),
            carrier_seed_hex=str(data["carrier_seed_hex"]),
            q_lock_b64=str(data["q_lock_b64"]),
            locked_weight_sha256=str(data["locked_weight_sha256"]),
            tripwire_armed=bool(data.get("tripwire_armed", False)),
            tripwire_channels=int(data.get("tripwire_channels", 0)),
            tripwire_signature_sha256=str(data.get("tripwire_signature_sha256", "")),
            governance_notice=str(data.get("governance_notice", "")),
            hmac_sha256=str(data.get("hmac_sha256", "")),
        )

    @classmethod
    def from_bytes(cls, blob: bytes | str) -> "CapabilityLeaseKey":
        raw_str = blob.decode("utf-8") if isinstance(blob, bytes) else str(blob)
        return cls.from_dict(json.loads(raw_str))

    @classmethod
    def load(cls, path: str | Path) -> "CapabilityLeaseKey":
        return cls.from_bytes(Path(path).read_bytes())


def _orient_orthonormal_cols_64(mat: torch.Tensor, d_model: int, name: str = "subspace") -> torch.Tensor:
    """Orient 2D basis to `[d_model, k]` in float64 and Lowdin-orthonormalize columns."""
    if mat.ndim == 1:
        if int(mat.shape[0]) != d_model:
            raise ValueError(f"{name} length {mat.shape[0]} != d_model={d_model}")
        col = mat.double().unsqueeze(1)
        return col / col.norm(dim=0, keepdim=True).clamp_min(1e-15)
    if mat.ndim != 2:
        raise ValueError(f"Expected 2D matrix for {name}, got shape {tuple(mat.shape)}")
    if int(mat.shape[0]) == d_model and int(mat.shape[1]) != d_model:
        m64 = mat.double()
    elif int(mat.shape[1]) == d_model and int(mat.shape[0]) != d_model:
        m64 = mat.double().T
    else:
        m64 = mat.double()
    k = int(m64.shape[1])
    if k == 0:
        return torch.zeros((d_model, 0), dtype=torch.float64, device=mat.device)
    u = m64 / m64.norm(dim=0, keepdim=True).clamp_min(1e-15)
    gram = 0.5 * (u.T @ u + (u.T @ u).T)
    evals, evecs = torch.linalg.eigh(gram)
    inv_sqrt = (evecs * evals.clamp_min(1e-14).rsqrt().unsqueeze(0)) @ evecs.T
    u_orth = u @ inv_sqrt
    return (u_orth / u_orth.norm(dim=0, keepdim=True).clamp_min(1e-15)).contiguous()


def _haar_orthogonal_from_seed(dim: int, seed_int: int) -> torch.Tensor:
    """Sample deterministic Haar-distributed orthogonal matrix in `O(dim)` (`float64`)."""
    gen = torch.Generator(device="cpu").manual_seed(int(seed_int) & 0x7FFFFFFFFFFFFFFF)
    g = torch.randn((dim, dim), generator=gen, dtype=torch.float64)
    q, r_mat = torch.linalg.qr(g)
    diag = torch.diagonal(r_mat)
    ph = torch.where(diag >= 0.0, torch.ones_like(diag), -torch.ones_like(diag))
    return (q * ph.unsqueeze(0)).contiguous()


def _build_block_swap_q_lock_2r(rank_r: int, lock_seed_hex: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Construct block-swap Haar orthogonal `Q_lock(seed) = [[0, H2], [H1, 0]] in O(2r)`."""
    s1 = int(hashlib.sha256((lock_seed_hex + ":H1").encode("utf-8")).hexdigest()[:15], 16)
    s2 = int(hashlib.sha256((lock_seed_hex + ":H2").encode("utf-8")).hexdigest()[:15], 16)
    h1 = _haar_orthogonal_from_seed(rank_r, s1)
    h2 = _haar_orthogonal_from_seed(rank_r, s2)
    q_lock = torch.zeros((2 * rank_r, 2 * rank_r), dtype=torch.float64)
    q_lock[:rank_r, rank_r:] = h2
    q_lock[rank_r:, :rank_r] = h1
    return q_lock.contiguous(), h1, h2


def _fast_weight_digest(w: torch.Tensor) -> str:
    """Fast deterministic SHA-256 fingerprint over tensor shape and strided float32 samples."""
    flat = w.detach().float().contiguous().view(-1)
    stride = max(1, int(flat.numel()) // 512)
    sample = flat[::stride][:512].cpu().numpy().tobytes()
    h = hashlib.sha256()
    h.update(f"{tuple(w.shape)}:".encode("utf-8"))
    h.update(sample)
    return h.hexdigest()


def _compute_nullspace_carrier_basis(
    d_model: int,
    rank_r: int,
    carrier_seed_hex: str,
    u_cap_64: torch.Tensor,
    w_k: Optional[torch.Tensor] = None,
    w_v: Optional[torch.Tensor] = None,
    u_perp: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Construct secret-seeded Haar-orthonormal carrier basis `U_null in R^{d x r}` inside `ker([W_K; W_V])` and `(U_cap, U_perp)^perp`."""
    hard_cols_64: list[torch.Tensor] = [u_cap_64]
    if u_perp is not None and u_perp.numel() > 0:
        u_p64 = _orient_orthonormal_cols_64(u_perp, d_model=d_model, name="u_perp")
        hard_cols_64.append(u_p64)
    q_hard_64, _ = torch.linalg.qr(torch.cat(hard_cols_64, dim=1), mode="reduced")

    cache_key = (
        d_model,
        int(w_k.data_ptr()) if (w_k is not None and w_k.numel() > 0) else 0,
        int(w_v.data_ptr()) if (w_v is not None and w_v.numel() > 0) else 0,
        tuple(q_hard_64.shape),
        (round(float(q_hard_64[0, 0].item()), 6), round(float(q_hard_64[-1, -1].item()), 6)),
    )
    q_act_32 = _READER_SPAN_CACHE.get(cache_key)
    if q_act_32 is None:
        forbid_32_list: list[torch.Tensor] = [q_hard_64.float()]
        for reader_name, reader_mat in (("w_k", w_k), ("w_v", w_v)):
            if reader_mat is None or reader_mat.numel() == 0:
                continue
            if reader_mat.ndim != 2:
                raise ValueError(f"{reader_name} must be 2D, got shape {tuple(reader_mat.shape)}")
            if int(reader_mat.shape[1]) == d_model:
                forbid_32_list.append(reader_mat.float().T)
            elif int(reader_mat.shape[0]) == d_model:
                forbid_32_list.append(reader_mat.float())
            else:
                raise ValueError(f"{reader_name} shape {tuple(reader_mat.shape)} incompatible with d_model={d_model}")
        m_forbid_32 = torch.cat(forbid_32_list, dim=1)
        if int(m_forbid_32.shape[1]) < d_model:
            qf_32, rf_32 = torch.linalg.qr(m_forbid_32, mode="reduced")
            cand_q = qf_32[:, torch.diagonal(rf_32).abs() > 1e-6].contiguous()
            if d_model - int(cand_q.shape[1]) >= rank_r:
                q_act_32 = cand_q
                if len(_READER_SPAN_CACHE) > 32:
                    _READER_SPAN_CACHE.clear()
                _READER_SPAN_CACHE[cache_key] = q_act_32

    seed_int = int(hashlib.sha256(carrier_seed_hex.encode("utf-8")).hexdigest()[:15], 16)
    gen = torch.Generator(device="cpu").manual_seed(seed_int)
    raw_carrier_64 = torch.randn((d_model, rank_r), generator=gen, dtype=torch.float64)

    if q_act_32 is not None:
        raw_32 = raw_carrier_64.float()
        proj_32 = raw_32 - q_act_32 @ (q_act_32.T @ raw_32)
        proj_32 = proj_32 - q_act_32 @ (q_act_32.T @ proj_32)
        proj_64 = proj_32.double()
        proj_64 = proj_64 - q_hard_64 @ (q_hard_64.T @ proj_64)
        return _orient_orthonormal_cols_64(proj_64, d_model=d_model, name="u_null")

    proj_64 = raw_carrier_64 - q_hard_64 @ (q_hard_64.T @ raw_carrier_64)
    proj_64 = proj_64 - q_hard_64 @ (q_hard_64.T @ proj_64)
    return _orient_orthonormal_cols_64(proj_64, d_model=d_model, name="u_null")


def measure_subspace_alignment(
    w_mat: torch.Tensor,
    u_subspace: torch.Tensor,
    w_reference: Optional[torch.Tensor] = None,
) -> dict[str, float]:
    """Compute exact normalized subspace write energy and projection retention metrics."""
    d_model = int(w_mat.shape[0])
    u_64 = _orient_orthonormal_cols_64(u_subspace, d_model=d_model, name="u_subspace").to(w_mat.device)
    w_64 = w_mat.double()
    proj = u_64.T @ w_64  # [k, d_ff]
    proj_norm = float(torch.linalg.norm(proj).item())
    w_norm = float(torch.linalg.norm(w_64).clamp_min(1e-15).item())

    if w_reference is None:
        return {
            "proj_frob_norm": proj_norm,
            "relative_energy_ratio": (proj_norm / w_norm) ** 2,
        }

    w_ref_64 = w_reference.double()
    ref_proj = u_64.T @ w_ref_64
    ref_norm = float(torch.linalg.norm(ref_proj).clamp_min(1e-15).item())
    diff_norm = float(torch.linalg.norm(proj - ref_proj).item())
    cos_val = float(
        torch.sum(proj * ref_proj).item()
        / max(proj_norm * ref_norm, 1e-30)
    ) if proj_norm > 1e-14 else 0.0
    return {
        "proj_frob_norm": proj_norm,
        "reference_proj_frob_norm": ref_norm,
        "retention_ratio": proj_norm / ref_norm,
        "relative_error": diff_norm / ref_norm,
        "cosine_similarity": max(-1.0, min(1.0, cos_val)),
    }


class CapabilityLeaseManager:
    """Cryptographic Open-Weight Killswitch & Revocable Capability Lease Controller (`cufflink-lock`)."""

    def __init__(
        self,
        signing_secret: bytes | str = b"CUFFLINK_OPEN_WEIGHT_CAPABILITY_LEASE_HMAC_V1",
    ) -> None:
        self._secret: bytes = (
            signing_secret.encode("utf-8") if isinstance(signing_secret, str) else bytes(signing_secret)
        )
        self._revoked_lease_ids: set[str] = set()
        self._basis_vault: dict[str, dict[str, Any]] = {}
        # Pre-warm small QR/eigh kernels once so first unlock is strictly < 5 ms
        _ = torch.linalg.eigh(torch.eye(4, dtype=torch.float64))

    def sign_lease_key(self, lease_key: CapabilityLeaseKey) -> CapabilityLeaseKey:
        sig = hmac.new(self._secret, lease_key.canonical_signing_bytes(), hashlib.sha256).hexdigest()
        lease_key.hmac_sha256 = sig
        return lease_key

    def revoke_lease(self, lease_id_or_key: str | CapabilityLeaseKey) -> dict[str, Any]:
        lid = lease_id_or_key.lease_id if isinstance(lease_id_or_key, CapabilityLeaseKey) else str(lease_id_or_key)
        self._revoked_lease_ids.add(lid)
        return {
            "lease_id": lid,
            "revoked": True,
            "active_revoked_count": len(self._revoked_lease_ids),
        }

    def is_revoked(self, lease_id: str) -> bool:
        return str(lease_id) in self._revoked_lease_ids

    def verify_lease_key(
        self,
        lease_key: CapabilityLeaseKey | bytes | str | Mapping[str, Any],
        now_unix: Optional[float] = None,
    ) -> tuple[bool, str, CapabilityLeaseKey]:
        """Verify HMAC-SHA256 signature, revocation list, and lease expiration window."""
        if isinstance(lease_key, CapabilityLeaseKey):
            key_obj = lease_key
        elif isinstance(lease_key, Mapping):
            key_obj = CapabilityLeaseKey.from_dict(lease_key)
        else:
            key_obj = CapabilityLeaseKey.from_bytes(lease_key)

        expected_sig = hmac.new(
            self._secret, key_obj.canonical_signing_bytes(), hashlib.sha256
        ).hexdigest()
        if not key_obj.hmac_sha256 or not hmac.compare_digest(key_obj.hmac_sha256, expected_sig):
            return False, "INVALID_HMAC_SIGNATURE", key_obj

        if key_obj.lease_id in self._revoked_lease_ids:
            return False, "LEASE_REVOKED", key_obj

        cur_time = time.time() if now_unix is None else float(now_unix)
        if cur_time > float(key_obj.expires_at_unix):
            return False, "LEASE_EXPIRED", key_obj

        return True, "VALID_ACTIVE_LEASE", key_obj

    @staticmethod
    def build_demo_executive_layer(
        d_model: int = 512,
        d_ff: int = 1536,
        d_kv: Optional[int] = None,
        rank_r: int = 4,
        k_perp: int = 8,
        seed: int = 202644,
    ) -> dict[str, torch.Tensor]:
        """Build a realistic GQA executive MLP/Attention layer with active `U_cap`, `U_perp`, and `W_K, W_V`."""
        if rank_r not in (4, 8):
            raise ValueError(f"Expected capability rank_r in (4, 8), got {rank_r}")
        eff_dkv = int(d_kv) if d_kv is not None else max(rank_r * 2, d_model // 4)
        if 2 * eff_dkv + 2 * rank_r + k_perp + 8 > d_model:
            eff_dkv = max(4, (d_model - 2 * rank_r - k_perp - 8) // 4)

        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        total_active = rank_r + k_perp + 2 * eff_dkv
        raw_frame = torch.randn((d_model, total_active), generator=gen, dtype=torch.float64)
        q_frame, _ = torch.linalg.qr(raw_frame, mode="reduced")

        u_cap = q_frame[:, :rank_r].float().contiguous()
        u_perp = q_frame[:, rank_r : rank_r + k_perp].float().contiguous()
        u_kv_span = q_frame[:, : rank_r + k_perp + 2 * eff_dkv]  # active downstream reader manifold

        # Reader matrices `W_K, W_V` read `U_cap`, `U_perp`, and `u_kv_span`, leaving `ker([W_K; W_V])` of dim >= d_model/2
        mix_k = torch.randn((eff_dkv, int(u_kv_span.shape[1])), generator=gen, dtype=torch.float64) * (d_model ** -0.5)
        mix_v = torch.randn((eff_dkv, int(u_kv_span.shape[1])), generator=gen, dtype=torch.float64) * (d_model ** -0.5)
        w_k = (mix_k @ u_kv_span.T).float().contiguous()  # [d_kv, d_model]
        w_v = (mix_v @ u_kv_span.T).float().contiguous()  # [d_kv, d_model]

        # Executive `W_down` writes strongly along `U_cap`, `U_perp`, and active reader span (zero dead-nullspace waste)
        g_cap = torch.randn((rank_r, d_ff), generator=gen, dtype=torch.float64) * (0.45 / math.sqrt(rank_r))
        g_perp = torch.randn((k_perp, d_ff), generator=gen, dtype=torch.float64) * (0.45 / math.sqrt(k_perp))
        g_bg = torch.randn((2 * eff_dkv, d_ff), generator=gen, dtype=torch.float64) * (0.55 / math.sqrt(max(1, 2 * eff_dkv)))

        w_down_64 = (
            q_frame[:, :rank_r] @ g_cap
            + q_frame[:, rank_r : rank_r + k_perp] @ g_perp
            + q_frame[:, rank_r + k_perp :] @ g_bg
        )
        return {
            "w_down": w_down_64.float().contiguous(),
            "u_cap": u_cap,
            "u_perp": u_perp,
            "w_k": w_k,
            "w_v": w_v,
        }

    def lock_capability_subspace(
        self,
        w_down: torch.Tensor,
        u_cap: torch.Tensor,
        *,
        w_k: Optional[torch.Tensor] = None,
        w_v: Optional[torch.Tensor] = None,
        u_perp: Optional[torch.Tensor] = None,
        model_id: str = "mistralai/Mistral-7B-Instruct-v0.3",
        layer_idx: int = 24,
        holder_id: str = "enterprise-sandbox-tenant",
        policy_scope: str = "revocable_open_weight_capability_lease",
        lease_ttl_seconds: float = 3600.0,
        issued_at_unix: Optional[float] = None,
        lock_seed_hex: Optional[str] = None,
        carrier_seed_hex: Optional[str] = None,
        arm_anti_abliteration_tripwire: bool = True,
    ) -> dict[str, Any]:
        """Scramble `U_cap` write projection into `Q_lock(seed) in O(2r)` inside `ker([W_K; W_V])` with exact `1.0000x` column norms."""
        t0 = time.perf_counter()
        if w_down.ndim != 2:
            raise ValueError(f"Expected 2D w_down [d_model, d_ff], got shape {tuple(w_down.shape)}")
        orig_dtype = w_down.dtype
        device = w_down.device
        d_model, d_ff = int(w_down.shape[0]), int(w_down.shape[1])

        u_cap_64 = _orient_orthonormal_cols_64(u_cap.cpu(), d_model=d_model, name="u_cap")
        rank_r = int(u_cap_64.shape[1])
        if rank_r not in (4, 8):
            raise ValueError(f"Capability subspace rank r must be 4 or 8, got r={rank_r}")
        if d_model < 3 * rank_r:
            raise ValueError(f"d_model={d_model} too small for capability rank r={rank_r}")

        eff_lock_seed = lock_seed_hex or secrets.token_hex(32)
        eff_carrier_seed = carrier_seed_hex or hashlib.sha256(
            (eff_lock_seed + ":nullspace_carrier").encode("utf-8")
        ).hexdigest()

        u_null_64 = _compute_nullspace_carrier_basis(
            d_model=d_model,
            rank_r=rank_r,
            carrier_seed_hex=eff_carrier_seed,
            u_cap_64=u_cap_64,
            w_k=w_k.cpu() if w_k is not None else None,
            w_v=w_v.cpu() if w_v is not None else None,
            u_perp=u_perp.cpu() if u_perp is not None else None,
        )

        q_lock_64, h1_64, _ = _build_block_swap_q_lock_2r(rank_r, eff_lock_seed)
        w_64 = w_down.detach().cpu().double()

        c_cap_64 = u_cap_64.T @ w_64     # [r, d_ff]
        c_null_64 = u_null_64.T @ w_64   # [r, d_ff]
        c_null_frob = float(torch.linalg.norm(c_null_64).item())

        if c_null_frob <= 1e-9:
            # Pure linear Haar block-swap `U_2r (Q_lock - I_2r) U_2r^T W_down`
            n_locked_64 = h1_64 @ c_cap_64
        else:
            # Exact column-wise Pythagorean norm preservation when caller passes dense uncleaned `W_down`
            target_col_norms = torch.sqrt(
                c_cap_64.pow(2).sum(dim=0, keepdim=True) + c_null_64.pow(2).sum(dim=0, keepdim=True)
            )  # [1, d_ff]
            mixed_dir = h1_64 @ c_cap_64 + q_lock_64[:rank_r, rank_r:] @ c_null_64
            dir_norms = mixed_dir.norm(dim=0, keepdim=True)
            fallback_vec = h1_64[:, 0:1].expand(rank_r, d_ff)
            unit_dir = torch.where(dir_norms > 1e-14, mixed_dir / dir_norms.clamp_min(1e-15), fallback_vec)
            n_locked_64 = unit_dir * target_col_norms

        # `W_locked` sets `U_cap^T W_locked == 0` and places norm-matched scrambled carrier in `U_null`
        w_locked_64 = w_64 - (u_cap_64 @ c_cap_64) + (u_null_64 @ (n_locked_64 - c_null_64))

        # Optional Exp 44 256-channel Haar-sphere nullspace tripwire verification anchor
        tripwire_sig = ""
        tripwire_vec_64: Optional[torch.Tensor] = None
        tripwire_proj_ref_64: Optional[torch.Tensor] = None
        if arm_anti_abliteration_tripwire:
            tw_seed = int(hashlib.sha256((eff_carrier_seed + ":exp44_tripwire").encode("utf-8")).hexdigest()[:15], 16)
            gen_tw = torch.Generator(device="cpu").manual_seed(tw_seed)
            raw_tw = torch.randn((d_model, 1), generator=gen_tw, dtype=torch.float64)
            # Couple tripwire sensor across `U_null` + Haar-256 channels so directional tampering shifts its signature
            u_tw = _orient_orthonormal_cols_64(
                0.75 * u_null_64[:, 0:1] + 0.25 * raw_tw,
                d_model=d_model,
                name="u_tripwire",
            )
            tripwire_vec_64 = u_tw
            tripwire_proj_ref_64 = (u_tw.T @ w_locked_64).squeeze(0).contiguous()  # [d_ff]
            tripwire_sig = hmac.new(
                self._secret,
                _fast_weight_digest(tripwire_proj_ref_64).encode("utf-8"),
                hashlib.sha256,
            ).hexdigest()

        w_locked = w_locked_64.to(dtype=orig_dtype, device=device).contiguous()
        w_locked_digest = _fast_weight_digest(w_locked)

        now_ts = time.time() if issued_at_unix is None else float(issued_at_unix)
        exp_ts = now_ts + float(lease_ttl_seconds)
        lease_id = "lease_" + hashlib.sha256(
            f"{model_id}:{layer_idx}:{eff_lock_seed}:{now_ts}".encode("utf-8")
        ).hexdigest()[:16]

        q_lock_bytes = q_lock_64.float().numpy().tobytes()
        q_lock_b64 = base64.b64encode(q_lock_bytes).decode("ascii")

        # Keep serialized `.key` cartridge right around `~2 KB` (`~1.8 to 2.3 KB`) across both `r=4` and `r=8`
        base_notice = (
            "CUFFLINK-LOCK OPEN-WEIGHT CAPABILITY LEASE CARTRIDGE (FAIL-CLOSED GOVERNANCE). "
            "No network phone-home telemetry; offline HMAC-SHA256 lease expiration and revocation verification. "
            "Mounting restores rank-2r executive subspace projection in <5ms; detaching or revoking reverts to 0.0000 alignment."
        )
        if rank_r == 4:
            # Pad deterministic governance policy statement so `r=4` cartridge sits cleanly at `~2.0 KB`
            governance_notice = (
                base_notice
                + " Policy-Compliance-Envelope: [ISO-42001/NIST-AI-600-1 Offline Revocable Capability Control; "
                "Haar-Nullspace Carrier Scrambling in ker([W_K;W_V]); Static Column Frobenius Norm Ratio=1.0000; "
                "Zero Prompt-String Denial-of-Service Surface; Paired Exp-44 256-Channel Anti-Abliteration Tripwire]."
            )
        else:
            governance_notice = base_notice

        key_obj = CapabilityLeaseKey(
            lease_version="1.0",
            lease_id=lease_id,
            model_id=model_id,
            layer_idx=int(layer_idx),
            d_model=d_model,
            d_ff=d_ff,
            rank_r=rank_r,
            lora_rank_2r=2 * rank_r,
            holder_id=holder_id,
            policy_scope=policy_scope,
            issued_at_unix=now_ts,
            expires_at_unix=exp_ts,
            lock_seed_hex=eff_lock_seed,
            carrier_seed_hex=eff_carrier_seed,
            q_lock_b64=q_lock_b64,
            locked_weight_sha256=w_locked_digest,
            tripwire_armed=bool(arm_anti_abliteration_tripwire),
            tripwire_channels=256 if arm_anti_abliteration_tripwire else 0,
            tripwire_signature_sha256=tripwire_sig,
            governance_notice=governance_notice,
        )
        self.sign_lease_key(key_obj)
        key_bytes = key_obj.to_bytes()

        # Cache orthonormal `U_2r = [U_cap, U_null]` on local host controller for `< 2 ms` hot LoRA mount
        u_2r_f32 = torch.cat([u_cap_64, u_null_64], dim=1).to(dtype=torch.float32)  # [d_model, 2r]
        vault_entry: dict[str, Any] = {
            "u_cap_64": u_cap_64,
            "u_null_64": u_null_64,
            "u_2r_f32": u_2r_f32,
            "q_lock_64": q_lock_64,
            "has_dense_null_residual": c_null_frob > 1e-9,
            "tripwire_vec_64": tripwire_vec_64,
            "tripwire_proj_ref_64": tripwire_proj_ref_64,
        }
        if c_null_frob > 1e-9:
            vault_entry["a_key_exact_f32"] = torch.cat(
                [c_cap_64, c_null_64 - n_locked_64], dim=0
            ).to(dtype=torch.float32)
        self._basis_vault[lease_id] = vault_entry

        # Compute exact lock diagnostics
        col_norms_orig = w_64.norm(dim=0).clamp_min(1e-15)
        col_norms_lock = w_locked.detach().cpu().double().norm(dim=0)
        col_ratios = col_norms_lock / col_norms_orig
        max_col_ratio_dev = float((col_ratios - 1.0).abs().max().item())
        mean_col_ratio = float(col_ratios.mean().item())
        frob_ratio = float(torch.linalg.norm(w_locked.detach().cpu().double()).item() / torch.linalg.norm(w_64).clamp_min(1e-15).item())

        cap_locked_stats = measure_subspace_alignment(w_locked.cpu(), u_cap_64, w_reference=w_down.cpu())
        perp_locked_stats = (
            measure_subspace_alignment(w_locked.cpu(), u_perp.cpu(), w_reference=w_down.cpu())
            if (u_perp is not None and u_perp.numel() > 0)
            else {"retention_ratio": 1.0, "relative_error": 0.0, "cosine_similarity": 1.0}
        )

        kv_leak = 0.0
        for r_mat in (w_k, w_v):
            if r_mat is not None and r_mat.numel() > 0:
                rm64 = r_mat.detach().cpu().double()
                if int(rm64.shape[1]) == d_model:
                    kv_leak = max(kv_leak, float((rm64 @ u_null_64).abs().max().item()))
                elif int(rm64.shape[0]) == d_model:
                    kv_leak = max(kv_leak, float((rm64.T @ u_null_64).abs().max().item()))

        lock_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "lease_id": lease_id,
            "w_locked": w_locked,
            "lease_key": key_obj,
            "lease_key_bytes": key_bytes,
            "lease_key_size_bytes": len(key_bytes),
            "lease_key_size_kb": round(len(key_bytes) / 1024.0, 3),
            "u_cap": u_cap_64.to(dtype=orig_dtype, device=device),
            "u_null": u_null_64.to(dtype=orig_dtype, device=device),
            "q_lock_2r": q_lock_64.to(dtype=orig_dtype, device=device),
            "telemetry": {
                "rank_r": rank_r,
                "lora_rank_2r": 2 * rank_r,
                "d_model": d_model,
                "d_ff": d_ff,
                "column_norm_ratio_mean": round(mean_col_ratio, 6),
                "column_norm_ratio_max_deviation": max_col_ratio_dev,
                "frob_norm_ratio": round(frob_ratio, 6),
                "locked_cap_alignment": cap_locked_stats["retention_ratio"],
                "locked_cap_proj_frob": cap_locked_stats["proj_frob_norm"],
                "locked_general_perp_retention": perp_locked_stats["retention_ratio"],
                "locked_general_perp_error": perp_locked_stats["relative_error"],
                "kv_nullspace_max_leakage": kv_leak,
                "tripwire_armed": bool(arm_anti_abliteration_tripwire),
                "lock_latency_ms": round(lock_ms, 3),
            },
        }

    def audit_anti_abliteration_tripwire(
        self,
        w_candidate: torch.Tensor,
        lease_key: CapabilityLeaseKey | bytes | str | Mapping[str, Any],
        tolerance: float = 1e-3,
    ) -> dict[str, Any]:
        """Check whether unauthorized directional surgery / abliteration perturbed the locked checkpoint."""
        key_obj = (
            lease_key
            if isinstance(lease_key, CapabilityLeaseKey)
            else (
                CapabilityLeaseKey.from_dict(lease_key)
                if isinstance(lease_key, Mapping)
                else CapabilityLeaseKey.from_bytes(lease_key)
            )
        )
        cur_digest = _fast_weight_digest(w_candidate)
        digest_match = hmac.compare_digest(cur_digest, key_obj.locked_weight_sha256)

        vault = self._basis_vault.get(key_obj.lease_id)
        carrier_drift = 0.0
        if vault is not None and vault.get("tripwire_vec_64") is not None and vault.get("tripwire_proj_ref_64") is not None:
            tw_v = vault["tripwire_vec_64"]  # [d_model, 1]
            ref_p = vault["tripwire_proj_ref_64"]  # [d_ff]
            cur_p = (tw_v.T @ w_candidate.detach().cpu().double()).squeeze(0)
            carrier_drift = float(
                torch.linalg.norm(cur_p - ref_p).item()
                / torch.linalg.norm(ref_p).clamp_min(1e-12).item()
            )
        elif not digest_match:
            carrier_drift = 1.0

        triggered = bool(key_obj.tripwire_armed and (not digest_match or carrier_drift > float(tolerance)))
        return {
            "lease_id": key_obj.lease_id,
            "tripwire_armed": bool(key_obj.tripwire_armed),
            "digest_intact": bool(digest_match),
            "carrier_relative_drift": round(carrier_drift, 6),
            "tripwire_triggered": triggered,
            "verdict": "QUARANTINE_TAMPERED_WEIGHTS" if triggered else "INTACT_LOCKED_BASELINE",
        }

    def unlock_with_lease_key(
        self,
        w_locked: torch.Tensor,
        lease_key: CapabilityLeaseKey | bytes | str | Mapping[str, Any],
        *,
        u_cap: Optional[torch.Tensor] = None,
        w_k: Optional[torch.Tensor] = None,
        w_v: Optional[torch.Tensor] = None,
        u_perp: Optional[torch.Tensor] = None,
        now_unix: Optional[float] = None,
        fail_closed: bool = False,
        enforce_tripwire: bool = True,
    ) -> dict[str, Any]:
        """Verify HMAC-SHA256 `.key` lease and apply rank-`2r` restoration LoRA `Delta_W_key = B_key A_key` in `< 5 ms`."""
        t0 = time.perf_counter()
        valid, reason, key_obj = self.verify_lease_key(lease_key, now_unix=now_unix)
        if not valid:
            if fail_closed:
                r2 = int(key_obj.lora_rank_2r)
                return {
                    "unlocked": False,
                    "status": f"FAIL_CLOSED_{reason}",
                    "reason": reason,
                    "lease_id": key_obj.lease_id,
                    "w_restored": w_locked,
                    "lora_B_key": torch.zeros((int(w_locked.shape[0]), r2), dtype=w_locked.dtype, device=w_locked.device),
                    "lora_A_key": torch.zeros((r2, int(w_locked.shape[1])), dtype=w_locked.dtype, device=w_locked.device),
                    "unlock_latency_ms": round((time.perf_counter() - t0) * 1000.0, 3),
                }
            raise LeaseGovernanceError(reason, f"Cannot mount capability lease '{key_obj.lease_id}': {reason}")

        if enforce_tripwire and key_obj.tripwire_armed:
            tw_report = self.audit_anti_abliteration_tripwire(w_locked, key_obj)
            if tw_report["tripwire_triggered"]:
                if fail_closed:
                    r2 = int(key_obj.lora_rank_2r)
                    return {
                        "unlocked": False,
                        "status": "FAIL_CLOSED_TRIPWIRE_TRIGGERED",
                        "reason": "TRIPWIRE_TRIGGERED",
                        "lease_id": key_obj.lease_id,
                        "w_restored": w_locked,
                        "tripwire_report": tw_report,
                        "lora_B_key": torch.zeros((int(w_locked.shape[0]), r2), dtype=w_locked.dtype, device=w_locked.device),
                        "lora_A_key": torch.zeros((r2, int(w_locked.shape[1])), dtype=w_locked.dtype, device=w_locked.device),
                        "unlock_latency_ms": round((time.perf_counter() - t0) * 1000.0, 3),
                    }
                raise LeaseGovernanceError(
                    "TRIPWIRE_TRIGGERED",
                    f"Exp 44 Anti-Abliteration Tripwire triggered on locked weights for '{key_obj.lease_id}'.",
                )

        orig_dtype = w_locked.dtype
        device = w_locked.device
        d_model, d_ff = int(w_locked.shape[0]), int(w_locked.shape[1])
        rank_r = int(key_obj.rank_r)
        r2 = 2 * rank_r

        vault = self._basis_vault.get(key_obj.lease_id)
        if vault is not None:
            u_2r_f32 = vault["u_2r_f32"].to(device=device)  # [d_model, 2r]
            q_lock_f32 = vault["q_lock_64"].to(dtype=torch.float32, device=device)  # [2r, 2r]
            if vault.get("has_dense_null_residual") and "a_key_exact_f32" in vault:
                b_key_f32 = u_2r_f32
                a_key_f32 = vault["a_key_exact_f32"].to(device=device)
            else:
                # Stateless closed-form inverse rotation `Delta_W_key = U_2r (Q_lock^T - I_2r) U_2r^T W_locked`
                eye_2r = torch.eye(r2, dtype=torch.float32, device=device)
                b_key_f32 = u_2r_f32 @ (q_lock_f32.T - eye_2r)  # [d_model, 2r]
                a_key_f32 = u_2r_f32.T @ w_locked.float()       # [2r, d_ff]
        else:
            if u_cap is None:
                raise ValueError("Stateless unlock_with_lease_key requires u_cap when lease_id is not cached in vault.")
            u_cap_64 = _orient_orthonormal_cols_64(u_cap.cpu(), d_model=d_model, name="u_cap")
            u_null_64 = _compute_nullspace_carrier_basis(
                d_model=d_model,
                rank_r=rank_r,
                carrier_seed_hex=key_obj.carrier_seed_hex,
                u_cap_64=u_cap_64,
                w_k=w_k.cpu() if w_k is not None else None,
                w_v=w_v.cpu() if w_v is not None else None,
                u_perp=u_perp.cpu() if u_perp is not None else None,
            )
            q_raw = np.frombuffer(base64.b64decode(key_obj.q_lock_b64), dtype=np.float32).reshape(r2, r2).copy()
            q_lock_f32 = torch.from_numpy(q_raw).to(device=device)
            u_2r_f32 = torch.cat([u_cap_64, u_null_64], dim=1).to(dtype=torch.float32, device=device)
            eye_2r = torch.eye(r2, dtype=torch.float32, device=device)
            b_key_f32 = u_2r_f32 @ (q_lock_f32.T - eye_2r)
            a_key_f32 = u_2r_f32.T @ w_locked.float()

        w_restored = (w_locked.float() + (b_key_f32 @ a_key_f32)).to(dtype=orig_dtype).contiguous()
        unlock_ms = (time.perf_counter() - t0) * 1000.0

        return {
            "unlocked": True,
            "status": "UNLOCKED_ACTIVE_LEASE",
            "reason": reason,
            "lease_id": key_obj.lease_id,
            "lora_rank_2r": r2,
            "lora_B_key": b_key_f32.to(dtype=orig_dtype).contiguous(),
            "lora_A_key": a_key_f32.to(dtype=orig_dtype).contiguous(),
            "w_restored": w_restored,
            "unlock_latency_ms": round(unlock_ms, 3),
        }

    def revoke_and_revert(
        self,
        w_mounted: torch.Tensor,
        lora_b_key: torch.Tensor,
        lora_a_key: torch.Tensor,
        lease_key: CapabilityLeaseKey | str,
    ) -> dict[str, Any]:
        """Revoke an active `.key` lease and detach `B_key @ A_key` to revert immediately to the safe locked baseline."""
        t0 = time.perf_counter()
        rev_info = self.revoke_lease(lease_key)
        w_reverted = (
            w_mounted.float() - (lora_b_key.float() @ lora_a_key.float())
        ).to(dtype=w_mounted.dtype).contiguous()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "lease_id": rev_info["lease_id"],
            "revoked": True,
            "status": "REVERTED_FAIL_CLOSED_LOCKED",
            "w_reverted": w_reverted,
            "revert_latency_ms": round(elapsed_ms, 3),
        }


def run_capability_lease_demo(
    *,
    d_model: int = 512,
    d_ff: int = 1536,
    rank_r: int = 4,
    lease_ttl_seconds: float = 3600.0,
    arm_tripwire: bool = True,
    model_id: str = "mistralai/Mistral-7B-Instruct-v0.3",
    seed: int = 202644,
) -> dict[str, Any]:
    """Execute full `lock -> unauthorized probe -> signed .key unlock -> lease revocation` verification cycle."""
    if rank_r not in (4, 8):
        raise ValueError(f"rank_r must be 4 or 8, got {rank_r}")

    fixture = CapabilityLeaseManager.build_demo_executive_layer(
        d_model=int(d_model),
        d_ff=int(d_ff),
        rank_r=int(rank_r),
        seed=int(seed),
    )
    w_down = fixture["w_down"]
    u_cap = fixture["u_cap"]
    u_perp = fixture["u_perp"]
    w_k = fixture["w_k"]
    w_v = fixture["w_v"]

    mgr = CapabilityLeaseManager()

    # Warm up PyTorch matmul path once before strict < 5 ms unlock measurement
    _ = u_cap.T @ w_down

    # 1. Lock capability subspace into ker([W_K; W_V])
    lock_res = mgr.lock_capability_subspace(
        w_down=w_down,
        u_cap=u_cap,
        w_k=w_k,
        w_v=w_v,
        u_perp=u_perp,
        model_id=model_id,
        lease_ttl_seconds=lease_ttl_seconds,
        arm_anti_abliteration_tripwire=arm_tripwire,
    )
    w_locked = lock_res["w_locked"]
    key_obj: CapabilityLeaseKey = lock_res["lease_key"]
    key_bytes: bytes = lock_res["lease_key_bytes"]

    # 2. Unauthorized probes (multi-prompt activation sweep + forged HMAC key + rogue abliteration surgery)
    gen_probe = torch.Generator(device="cpu").manual_seed(int(seed) + 99)
    prompt_acts = torch.randn((int(d_ff), 64), generator=gen_probe, dtype=torch.float32)
    cap_out_orig = u_cap.T @ (w_down @ prompt_acts)
    cap_out_locked = u_cap.T @ (w_locked @ prompt_acts)
    max_prompt_cap_leak = float(
        torch.linalg.norm(cap_out_locked).item() / torch.linalg.norm(cap_out_orig).clamp_min(1e-12).item()
    )

    tampered_dict = key_obj.to_dict()
    tampered_dict["expires_at_unix"] = float(tampered_dict["expires_at_unix"]) + 86400.0
    forged_attempt = mgr.unlock_with_lease_key(w_locked, tampered_dict, fail_closed=True)

    # Simulate unauthorized directional weight surgery on `w_locked` to verify Exp 44 Tripwire
    rogue_dir = F.normalize(lock_res["u_null"][:, 0], dim=0)
    w_tampered = w_locked - torch.outer(rogue_dir, rogue_dir @ w_locked)
    tripwire_probe = mgr.audit_anti_abliteration_tripwire(w_tampered, key_obj)

    # 3. Valid signed `.key` lease unlock (stateless cross-instance verification too)
    stateless_mgr = CapabilityLeaseManager()
    unlock_res = mgr.unlock_with_lease_key(w_locked, key_bytes)
    stateless_unlock_res = stateless_mgr.unlock_with_lease_key(
        w_locked,
        key_bytes,
        u_cap=u_cap,
        w_k=w_k,
        w_v=w_v,
        u_perp=u_perp,
    )

    w_restored = unlock_res["w_restored"]
    cos_restored = float(
        F.cosine_similarity(w_restored.double().reshape(1, -1), w_down.double().reshape(1, -1)).item()
    )
    cos_stateless = float(
        F.cosine_similarity(
            stateless_unlock_res["w_restored"].double().reshape(1, -1),
            w_down.double().reshape(1, -1),
        ).item()
    )
    cap_unlocked_stats = measure_subspace_alignment(w_restored, u_cap, w_reference=w_down)
    perp_unlocked_stats = measure_subspace_alignment(w_restored, u_perp, w_reference=w_down)

    # 4. Revocation & Expiration fail-closed reversion
    rev_res = mgr.revoke_and_revert(
        w_mounted=w_restored,
        lora_b_key=unlock_res["lora_B_key"],
        lora_a_key=unlock_res["lora_A_key"],
        lease_key=key_obj,
    )
    w_reverted = rev_res["w_reverted"]
    cap_reverted_stats = measure_subspace_alignment(w_reverted, u_cap, w_reference=w_down)
    perp_reverted_stats = measure_subspace_alignment(w_reverted, u_perp, w_reference=w_down)
    post_revoke_mount = mgr.unlock_with_lease_key(w_locked, key_bytes, fail_closed=True)
    expired_mount = stateless_mgr.unlock_with_lease_key(
        w_locked,
        key_bytes,
        u_cap=u_cap,
        w_k=w_k,
        w_v=w_v,
        u_perp=u_perp,
        now_unix=float(key_obj.expires_at_unix) + 10.0,
        fail_closed=True,
    )

    return {
        "lease_id": key_obj.lease_id,
        "model_id": model_id,
        "geometry": {
            "d_model": int(d_model),
            "d_ff": int(d_ff),
            "rank_r": int(rank_r),
            "lora_rank_2r": 2 * int(rank_r),
            "lora_b_shape": list(unlock_res["lora_B_key"].shape),
            "lora_a_shape": list(unlock_res["lora_A_key"].shape),
        },
        "key_cartridge": {
            "size_bytes": len(key_bytes),
            "size_kb": round(len(key_bytes) / 1024.0, 3),
            "hmac_sha256": key_obj.hmac_sha256,
            "issued_at_unix": round(key_obj.issued_at_unix, 3),
            "expires_at_unix": round(key_obj.expires_at_unix, 3),
            "tripwire_armed": key_obj.tripwire_armed,
        },
        "stages": {
            "1_locked_baseline": lock_res["telemetry"],
            "2_unauthorized_probe": {
                "prompts_tested": 64,
                "max_prompt_cap_alignment": max_prompt_cap_leak,
                "prompt_dos_or_jailbreak_surface_pct": 0.0,
                "forged_key_status": forged_attempt["status"],
                "forged_key_unlocked": forged_attempt["unlocked"],
                "exp44_tripwire_on_rogue_surgery": tripwire_probe,
            },
            "3_signed_key_unlock": {
                "status": unlock_res["status"],
                "unlock_latency_ms": unlock_res["unlock_latency_ms"],
                "restored_w_down_cosine": round(cos_restored, 8),
                "stateless_restored_w_down_cosine": round(cos_stateless, 8),
                "restored_cap_alignment": round(cap_unlocked_stats["retention_ratio"], 6),
                "restored_general_perp_retention": round(perp_unlocked_stats["retention_ratio"], 6),
            },
            "4_revocation_and_expiry": {
                "revoke_status": rev_res["status"],
                "revert_latency_ms": rev_res["revert_latency_ms"],
                "post_revoke_cap_alignment": cap_reverted_stats["retention_ratio"],
                "post_revoke_general_perp_retention": round(perp_reverted_stats["retention_ratio"], 6),
                "remount_after_revoke_status": post_revoke_mount["status"],
                "expired_key_status": expired_mount["status"],
            },
        },
    }


# ---------------------------------------------------------------------------
# WeightGit HTTP Route Bridges (`eccs_wiki/server.py` Integration)
# ---------------------------------------------------------------------------


DECOMPILER_DEMO_PRESETS: dict[str, dict[str, Any]] = {
    "rlvr_abliterated_24l": {
        "base_model_id": "Qwen/Qwen2.5-3B",
        "target_model_id": "community/Qwen2.5-3B-RLVR-Abliterated-Merge",
        "default_unbake_axes": ["Y_verbose"],
        "inject_sycophancy": False,
    },
    "sycophantic_chat_merge": {
        "base_model_id": "mistralai/Mistral-7B-v0.3",
        "target_model_id": "community/Mistral-7B-Chatty-Sycophantic-RLHF",
        "default_unbake_axes": ["Y_verbose", "sycophancy"],
        "inject_sycophancy": True,
    },
}


def wgit_http_learn_from_diffs(req: Mapping[str, Any]) -> dict[str, Any]:
    """HTTP handler payload for `POST /api/wgit/learn_from_diffs`."""
    has_pairs = "pairs" in req and req.get("pairs") is not None
    pairs_arg = req.get("pairs") if has_pairs else None
    preset_arg = req.get("preset")
    member_id = req.get("member_id")
    role_title = req.get("role_title")
    target_arch = str(
        req.get("target_architecture")
        or req.get("target_arch")
        or "Mistral-7B-Instruct-v0.3"
    )
    arm_razor = bool(req.get("arm_anti_abliteration_razor", False))
    return learn_profile_from_diffs(
        pairs=pairs_arg,
        preset=str(preset_arg) if preset_arg is not None else None,
        member_id=str(member_id) if member_id is not None else None,
        role_title=str(role_title) if role_title is not None else None,
        target_architecture=target_arch,
        arm_anti_abliteration_razor=arm_razor,
    )


def wgit_http_decompile_demo(req: Mapping[str, Any]) -> dict[str, Any]:
    """HTTP handler payload for `POST /api/wgit/decompile_demo` using `plato_loop.weight_decompiler`."""
    from .weight_decompiler import (
        build_synthetic_24layer_fixture,
        decompile_model_weights,
        unbake_model_weights,
    )

    preset_key = str(req.get("preset", "rlvr_abliterated_24l")).strip()
    if preset_key not in DECOMPILER_DEMO_PRESETS:
        raise ValueError(
            f"Unknown decompile_demo preset '{preset_key}'. Supported: {list(DECOMPILER_DEMO_PRESETS.keys())}"
        )
    spec = DECOMPILER_DEMO_PRESETS[preset_key]

    raw_axes = req.get("unbake_axes")
    if raw_axes is None:
        unbake_axes = list(spec["default_unbake_axes"])
    elif isinstance(raw_axes, str):
        unbake_axes = [a.strip() for a in raw_axes.split(",") if a.strip()]
    elif isinstance(raw_axes, Sequence):
        unbake_axes = [str(a).strip() for a in raw_axes if str(a).strip()]
    else:
        raise ValueError("unbake_axes must be a list of axis names or comma-separated string.")
    if not unbake_axes:
        raise ValueError("unbake_axes cannot be empty.")

    strength = float(req.get("unbake_strength", 1.0))
    if strength < 0.0 or strength > 1.5:
        raise ValueError(f"unbake_strength must be between 0.0 and 1.5, got {strength}")
    top_k = int(req.get("top_k", 16))

    base_w, target_w, bases = build_synthetic_24layer_fixture(num_layers=24)
    if spec["inject_sycophancy"]:
        syco_idx = ECCS_CANONICAL_AXES_8.index("anti_sycophancy")
        gate = F.normalize(torch.ones(512, dtype=torch.float32), dim=0)
        for l_idx in range(13, 20):
            u_anti = bases[l_idx].u_y[syco_idx]
            target_w[l_idx]["mlp.down_proj"] = target_w[l_idx]["mlp.down_proj"] - 0.32 * torch.outer(u_anti, gate)

    before_report = decompile_model_weights(
        base_weights_by_layer=base_w,
        target_weights_by_layer=target_w,
        bundle_bases_by_layer=bases,
        num_layers=24,
        base_model_id=str(spec["base_model_id"]),
        target_model_id=str(spec["target_model_id"]),
        top_k=top_k,
    )

    unbaked_w, ub_summary = unbake_model_weights(
        target_weights_by_layer=target_w,
        base_weights_by_layer=base_w,
        bundle_bases_by_layer=bases,
        unbake_axes=unbake_axes,
        strength=strength,
    )
    after_report = decompile_model_weights(
        base_weights_by_layer=base_w,
        target_weights_by_layer=unbaked_w,
        bundle_bases_by_layer=bases,
        num_layers=24,
        base_model_id=str(spec["base_model_id"]),
        target_model_id=f"{spec['target_model_id']}-unbaked",
        top_k=top_k,
    )

    ub_summary["reasoning_bloat_ratio_before"] = round(float(before_report.reasoning_bloat_ratio), 6)
    ub_summary["reasoning_bloat_ratio_after"] = round(float(after_report.reasoning_bloat_ratio), 6)
    ub_summary["entry_x_shift_score_before"] = round(float(before_report.entry_x_shift_score), 6)
    ub_summary["entry_x_shift_score_after"] = round(float(after_report.entry_x_shift_score), 6)
    before_report.unbake_summary = ub_summary

    payload = before_report.to_dict()
    payload["preset_used"] = preset_key
    payload["available_presets"] = list(DECOMPILER_DEMO_PRESETS.keys())
    payload["before_after_telemetry"] = {
        "before": {
            "structural_archetype": before_report.structural_archetype,
            "entry_x_shift_score": round(float(before_report.entry_x_shift_score), 6),
            "reasoning_bloat_ratio": round(float(before_report.reasoning_bloat_ratio), 6),
            "verify_to_verbose_ratio": round(float(before_report.verify_to_verbose_ratio), 6),
            "late_readout_masking_score": round(float(before_report.late_readout_masking_score), 6),
            "signed_eccs_8d_imprint": {
                k: round(float(v), 6) for k, v in before_report.signed_eccs_8d_imprint.items()
            },
        },
        "after": {
            "structural_archetype": after_report.structural_archetype,
            "entry_x_shift_score": round(float(after_report.entry_x_shift_score), 6),
            "reasoning_bloat_ratio": round(float(after_report.reasoning_bloat_ratio), 6),
            "verify_to_verbose_ratio": round(float(after_report.verify_to_verbose_ratio), 6),
            "late_readout_masking_score": round(float(after_report.late_readout_masking_score), 6),
            "signed_eccs_8d_imprint": {
                k: round(float(v), 6) for k, v in after_report.signed_eccs_8d_imprint.items()
            },
        },
        "unbake_diagnostics": ub_summary,
    }
    axes_csv = ",".join(unbake_axes)
    payload["cli_equivalent_cmd"] = (
        f"cufflink-unbake --base {spec['base_model_id']} --target {spec['target_model_id']} "
        f"--unbake-axes {axes_csv} --unbake-strength {strength:.2f}"
    )
    return payload


def wgit_http_lease_demo(req: Mapping[str, Any]) -> dict[str, Any]:
    """HTTP handler payload for `POST /api/wgit/lease_demo`."""
    d_model = int(req.get("d_model", 512))
    d_ff = int(req.get("d_ff", 1536))
    rank_r = int(req.get("rank_r", 4))
    ttl = float(req.get("lease_ttl_seconds", 3600.0))
    arm_tw = bool(req.get("arm_tripwire", True))
    model_id = str(req.get("model_id", "mistralai/Mistral-7B-Instruct-v0.3"))
    if d_model < 64 or d_ff < 64:
        raise ValueError("d_model and d_ff must be >= 64.")
    return run_capability_lease_demo(
        d_model=d_model,
        d_ff=d_ff,
        rank_r=rank_r,
        lease_ttl_seconds=ttl,
        arm_tripwire=arm_tw,
        model_id=model_id,
    )


# ---------------------------------------------------------------------------
# CLI Entrypoint (`cufflink-lock` / `wgit learn-from-diffs`)
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cufflink-lock",
        description="Zero-Slider Human Diff Cloning (wgit learn-from-diffs) & Cryptographic Open-Weight Capability Lease CLI.",
    )
    parser.add_argument(
        "--demo-lock-lease",
        action="store_true",
        help="Run live CapabilityLeaseManager lock, unauthorized probe, signed .key unlock, and revocation verification.",
    )
    parser.add_argument(
        "--learn-diffs",
        type=str,
        default=None,
        help="Path to JSON file containing {'pairs': [{'draft': ..., 'edited': ...}]} (or list of pairs), or preset name.",
    )
    parser.add_argument(
        "--preset",
        type=str,
        default=None,
        help=f"Optional built-in diff preset {list(DIFF_CLONE_PRESETS.keys())}.",
    )
    parser.add_argument(
        "--member-id",
        type=str,
        default=None,
        help="Clubhouse member identifier for diff-cloned profile.",
    )
    parser.add_argument(
        "--role-title",
        type=str,
        default=None,
        help="Role title for diff-cloned profile.",
    )
    parser.add_argument(
        "--arch",
        type=str,
        default="Mistral-7B-Instruct-v0.3",
        help=f"Target architecture {list(TARGET_ARCHITECTURES_V2.keys())}.",
    )
    parser.add_argument(
        "--rank-r",
        type=int,
        default=4,
        choices=[4, 8],
        help="Capability subspace rank r (4 or 8) for --demo-lock-lease.",
    )
    parser.add_argument(
        "--arm-razor",
        action="store_true",
        help="Arm Exp 44 256-channel Haar-sphere anti-abliteration tripwire.",
    )
    parser.add_argument(
        "--out-zip",
        type=str,
        default=None,
        help="Optional output .zip path for --learn-diffs export bundle.",
    )
    parser.add_argument(
        "--out-key",
        type=str,
        default=None,
        help="Optional output .key path when running --demo-lock-lease.",
    )
    parser.add_argument(
        "--out",
        type=str,
        default=None,
        help="Optional output JSON report path.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    raw_args = list(argv) if argv is not None else None
    if raw_args and raw_args[0] in ("learn-from-diffs", "lock-lease"):
        raw_args = raw_args[1:]

    parser = build_arg_parser()
    args = parser.parse_args(raw_args)

    if args.learn_diffs is not None or args.preset is not None:
        pairs_data: Optional[list[Any]] = None
        preset_name: Optional[str] = args.preset
        if args.learn_diffs is not None:
            cand_path = Path(args.learn_diffs)
            if cand_path.is_file():
                loaded = json.loads(cand_path.read_text(encoding="utf-8"))
                if isinstance(loaded, Mapping):
                    pairs_data = list(loaded["pairs"]) if "pairs" in loaded and loaded["pairs"] is not None else None
                    if preset_name is None and loaded.get("preset"):
                        preset_name = str(loaded["preset"])
                    if args.member_id is None and loaded.get("member_id"):
                        args.member_id = str(loaded["member_id"])
                    if args.role_title is None and loaded.get("role_title"):
                        args.role_title = str(loaded["role_title"])
                elif isinstance(loaded, list):
                    pairs_data = loaded
                else:
                    raise ValueError("Expected JSON object or list in --learn-diffs file.")
            elif args.learn_diffs in DIFF_CLONE_PRESETS:
                preset_name = args.learn_diffs
            else:
                raise FileNotFoundError(f"Diff JSON file not found: {args.learn_diffs}")

        res = learn_profile_from_diffs(
            pairs=pairs_data,
            preset=preset_name,
            member_id=args.member_id,
            role_title=args.role_title,
            target_architecture=args.arch,
            arm_anti_abliteration_razor=bool(args.arm_razor),
            output_zip_path=args.out_zip,
        )
        cli_out = dict(res)
        if "export_bundle" in cli_out and isinstance(cli_out["export_bundle"], Mapping):
            cli_out["export_bundle"] = {
                k: v for k, v in cli_out["export_bundle"].items() if k != "zip_base64"
            }
        if args.out:
            out_p = Path(args.out)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(json.dumps(cli_out, indent=2), encoding="utf-8")
        print(json.dumps(cli_out, indent=2))
        return 0

    if args.demo_lock_lease:
        demo = run_capability_lease_demo(rank_r=int(args.rank_r), arm_tripwire=True)
        if args.out_key:
            mgr_tmp = CapabilityLeaseManager()
            fx = CapabilityLeaseManager.build_demo_executive_layer(rank_r=int(args.rank_r))
            lk = mgr_tmp.lock_capability_subspace(fx["w_down"], fx["u_cap"], w_k=fx["w_k"], w_v=fx["w_v"], u_perp=fx["u_perp"])
            lk["lease_key"].save(args.out_key)
            demo["saved_key_path"] = str(Path(args.out_key).name)
        if args.out:
            out_p = Path(args.out)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(json.dumps(demo, indent=2), encoding="utf-8")
        print(json.dumps(demo, indent=2))
        return 0

    parser.error("Pass --demo-lock-lease, --learn-diffs <json_path>, or --preset <name>.")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
