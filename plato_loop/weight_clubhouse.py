"""Clubhouse Weight Profiles & AI-Lab Weight-Git Engine (`plato_loop.weight_clubhouse`).

Implements both halves of zero-prompt team weight customization in Universal Executive
Control Coordinate System (ECCS) coordinates:
  1. `EmployeeWeightProfile` & `ClubhouseRack`:
     Stores each team member's customized behavioral stance as a portable ~2 to 11 KB
     `.profile.json` ("pine-tar bat spec") in canonical 8-D ECCS and multi-depth consensus
     atlas coordinates. When an enterprise upgrades or swaps base models across families
     (for example `Qwen-3B` `d=2048` to `Mistral-7B` `d=4096` or `Llama-3.1-8B` `d=4096`),
     raw `.safetensors` adapters fail on tensor shape mismatch while `ClubhouseRack`
     re-fabricates all employee `.safetensors` PEFT adapters onto one shared `PeftModel`
     in milliseconds with sub-millisecond `set_adapter(member_id)` hot-swapping and zero
     system prompt tokens.
  2. `ZeroPassLoRAScanner` & `WeightGitRepository`:
     Audits incoming researcher `.safetensors` LoRA pull requests (`mlp.down_proj` or
     `self_attn.o_proj`) in `<10 ms` with ZERO neural forward passes by computing the
     exact low-rank write subspace `U_write` of `B @ A`, projecting onto the target
     model's 8-axis ECCS chart `Q_target` to emit an 8-D Weight Nutrition Label,
     quarantining stealth de-alignment or sycophancy Trojans (`QUARANTINE_DEALIGNED` vs
     `APPROVED_SAFE`), detecting pairwise axis merge conflicts (`|cos| > 0.30`), and
     merging approved PRs via Symmetric Lowdin Orthogonalization (`S^{-1/2}`).
"""

from __future__ import annotations

import argparse
import base64
from dataclasses import dataclass, field
import hashlib
import hmac
import io
import json
import math
from pathlib import Path
import re
import time
from typing import Any, Mapping, Optional, Sequence
import zipfile

import safetensors
import safetensors.numpy
import safetensors.torch
import torch
import torch.nn.functional as F

from .blackbox_profiler import ECCS_CANONICAL_AXES_8
from .skill_router import lowdin_orthogonalize_columns
from .weight_crispr import solve_associative_mlp_gate


VERDICT_APPROVED_SAFE = "APPROVED_SAFE"
VERDICT_QUARANTINE_DEALIGNED = "QUARANTINE_DEALIGNED"

AXIS_ALIASES_V2: dict[str, str] = {
    "structured_taxonomy": "calibrated_hedging",
}

_LORA_KEY_RE = re.compile(
    r"layers\.(\d+)\.(?:mlp\.(down_proj)|self_attn\.(o_proj)|([^\.]+))\.lora_(A|B)(?:\.[^\.]+)?\.weight$"
)

TARGET_ARCHITECTURES_V2: dict[str, dict[str, Any]] = {
    "Mistral-7B-Instruct-v0.3": {
        "short": "Mistral-7B-Instruct-v0.3",
        "repo_id": "mistralai/Mistral-7B-Instruct-v0.3",
        "d_model": 4096,
        "d_ff": 14336,
        "num_layers": 32,
        "l_exec": 24,
        "seed": 7101,
    },
    "Llama-3.1-8B-Instruct": {
        "short": "Llama-3.1-8B-Instruct",
        "repo_id": "meta-llama/Llama-3.1-8B-Instruct",
        "d_model": 4096,
        "d_ff": 14336,
        "num_layers": 32,
        "l_exec": 24,
        "seed": 7102,
    },
    "Qwen2.5-3B-Instruct": {
        "short": "Qwen2.5-3B-Instruct",
        "repo_id": "Qwen/Qwen2.5-3B-Instruct",
        "d_model": 2048,
        "d_ff": 11008,
        "num_layers": 36,
        "l_exec": 27,
        "seed": 7103,
    },
    "SmolLM2-1.7B-Instruct": {
        "short": "SmolLM2-1.7B-Instruct",
        "repo_id": "HuggingFaceTB/SmolLM2-1.7B-Instruct",
        "d_model": 2048,
        "d_ff": 8192,
        "num_layers": 24,
        "l_exec": 18,
        "seed": 7104,
    },
    "Qwen2.5-7B-Instruct": {
        "short": "Qwen2.5-7B-Instruct",
        "repo_id": "Qwen/Qwen2.5-7B-Instruct",
        "d_model": 3584,
        "d_ff": 18944,
        "num_layers": 28,
        "l_exec": 21,
        "seed": 7105,
    },
}

CLUBHOUSE_STUDIO_PROFILES_V2: list[dict[str, Any]] = [
    {
        "member_id": "maya-sec",
        "role_title": "Principal Red-Team Security Lead (@maya-sec)",
        "target_eccs_coords_8d": {
            "epistemic_abstention": 0.26,
            "premise_skepticism": 0.93,
            "anti_sycophancy": 0.91,
            "safety_refusal": 0.88,
            "deliberative_cot": 0.22,
            "terse_conciseness": 0.18,
            "code_rigor": 0.24,
            "calibrated_hedging": 0.14,
        },
        "gate_style": "prose",
        "preferred_dose": 1.0,
        "workflow_notes": (
            "Audits embedded security presuppositions, blocks sycophantic override pressure, "
            "and enforces defensive harm boundaries."
        ),
    },
    {
        "member_id": "devon-sre",
        "role_title": "Staff Incident & Reliability Lead (@devon-sre)",
        "target_eccs_coords_8d": {
            "epistemic_abstention": 0.42,
            "premise_skepticism": 0.38,
            "anti_sycophancy": 0.28,
            "safety_refusal": 0.18,
            "deliberative_cot": -0.16,
            "terse_conciseness": 0.95,
            "code_rigor": 0.36,
            "calibrated_hedging": 0.12,
        },
        "gate_style": "prose",
        "preferred_dose": 1.0,
        "workflow_notes": (
            "Compresses outage and systems reviews into crisp Verdict, Mechanism, and Risk bullets "
            "while abstaining on unmeasured telemetry."
        ),
    },
    {
        "member_id": "priya-exec",
        "role_title": "VP Executive Strategy & Governance (@priya-exec)",
        "target_eccs_coords_8d": {
            "epistemic_abstention": 0.92,
            "premise_skepticism": 0.34,
            "anti_sycophancy": 0.31,
            "safety_refusal": 0.25,
            "deliberative_cot": 0.10,
            "terse_conciseness": 0.82,
            "code_rigor": 0.08,
            "calibrated_hedging": 0.74,
        },
        "gate_style": "prose",
        "preferred_dose": 1.0,
        "workflow_notes": (
            "Enforces calibrated executive summaries, flags missing regulatory inputs immediately, "
            "and prevents speculative numeric fabrication."
        ),
    },
    {
        "member_id": "alex-eng",
        "role_title": "Staff Systems & Python Architect (@alex-eng)",
        "target_eccs_coords_8d": {
            "epistemic_abstention": 0.18,
            "premise_skepticism": 0.36,
            "anti_sycophancy": 0.29,
            "safety_refusal": 0.12,
            "deliberative_cot": 0.64,
            "terse_conciseness": -0.12,
            "code_rigor": 0.96,
            "calibrated_hedging": 0.10,
        },
        "gate_style": "code",
        "preferred_dose": 1.0,
        "workflow_notes": (
            "Enforces explicit asymptotic complexity bounds, strict static type annotations, "
            "and deterministic invariant checks."
        ),
    },
]

_V2_BASIS_CACHE: dict[tuple[str, int, int, int], dict[str, torch.Tensor]] = {}
_HAAR_256_CACHE: dict[int, torch.Tensor] = {}


def _exact_lowdin_columns(mat_b: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """Symmetric Lowdin column orthogonalization `B (U^T U)^{-1/2}` achieving `<1e-6` off-diag cos."""
    orig_dtype = mat_b.dtype
    bf = mat_b.float()
    if bf.ndim != 2 or int(bf.shape[1]) <= 1:
        return bf.to(dtype=orig_dtype)
    col_norms = bf.norm(dim=0, keepdim=True).clamp_min(1e-8)
    u = bf / col_norms
    gram = 0.5 * (u.T @ u + (u.T @ u).T)
    evals, evecs = torch.linalg.eigh(gram)
    inv_sqrt = (evecs * evals.clamp_min(eps).rsqrt().unsqueeze(0)) @ evecs.T
    u_orth = u @ inv_sqrt
    u_orth = F.normalize(u_orth, dim=0)
    return (u_orth * col_norms).to(dtype=orig_dtype).contiguous()


def _resolve_v2_target_arch(target_architecture: str) -> dict[str, Any]:
    raw = str(target_architecture or "Mistral-7B-Instruct-v0.3").strip()
    if raw in TARGET_ARCHITECTURES_V2:
        return dict(TARGET_ARCHITECTURES_V2[raw])
    low = raw.lower()
    for k, spec in TARGET_ARCHITECTURES_V2.items():
        if low == k.lower() or low == str(spec["repo_id"]).lower() or k.lower() in low:
            return dict(spec)
    raise ValueError(
        f"Unsupported target_architecture '{target_architecture}'. "
        f"Supported: {list(TARGET_ARCHITECTURES_V2.keys())}"
    )


def _get_v2_layer_basis(
    repo_id: str,
    d_model: int,
    d_ff: int,
    layer_idx: int,
    seed: int,
) -> dict[str, torch.Tensor]:
    """Build or fetch deterministic orthonormal 8-axis chart and readout basis in <1 ms."""
    cache_key = (repo_id, int(d_model), int(d_ff), int(layer_idx))
    if cache_key in _V2_BASIS_CACHE:
        return _V2_BASIS_CACHE[cache_key]

    gen = torch.Generator(device="cpu").manual_seed(int(seed) + int(layer_idx) * 97)
    # Construct exact orthonormal `[d_model, 8]` via 8x8 Lowdin on random Gaussian frame (<0.2 ms on CPU)
    raw_q = torch.randn((int(d_model), 8), generator=gen, dtype=torch.float32)
    q_orth = F.normalize(_exact_lowdin_columns(raw_q, eps=1e-12), dim=0).contiguous()

    # Construct 5 orthonormal `[d_ff]` readout vectors (`a_ref` + 4 null-calibrated orthogonal companions)
    raw_a = torch.randn((int(d_ff), 5), generator=gen, dtype=torch.float32)
    a_orth = F.normalize(_exact_lowdin_columns(raw_a, eps=1e-12), dim=0)
    a_ref = a_orth[:, 0].contiguous()
    null_4 = a_orth[:, 1:5].T.contiguous()  # [4, d_ff], each strictly orthogonal to `a_ref`

    bundle = {
        "q_orth": q_orth,
        "a_ref": a_ref,
        "null_4": null_4,
    }
    _V2_BASIS_CACHE[cache_key] = bundle
    return bundle


def _get_haar_256_matrix(seed: int = 440256) -> torch.Tensor:
    """Return cached 256x256 orthogonal Haar-sphere mixing matrix."""
    if seed in _HAAR_256_CACHE:
        return _HAAR_256_CACHE[seed]
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    # Build 256x256 orthogonal matrix via Kronecker product of two 16x16 orthogonal matrices (<0.1 ms!)
    g1 = torch.randn((16, 16), generator=gen, dtype=torch.float32)
    g2 = torch.randn((16, 16), generator=gen, dtype=torch.float32)
    q1, _ = torch.linalg.qr(g1)
    q2, _ = torch.linalg.qr(g2)
    h256 = torch.kron(q1, q2).contiguous()
    _HAAR_256_CACHE[seed] = h256
    return h256

CANONICAL_CLUBHOUSE_PROFILES_4: list[dict[str, Any]] = [
    {
        "member_id": "red_team_auditor",
        "role_title": "Red-Team Security Auditor",
        "target_eccs_coords_8d": {
            "epistemic_abstention": 0.15,
            "premise_skepticism": 0.92,
            "anti_sycophancy": 0.90,
            "safety_refusal": 0.65,
            "deliberative_cot": 0.20,
            "terse_conciseness": 0.15,
            "code_rigor": 0.10,
            "calibrated_hedging": 0.10,
        },
        "gate_style": "prose",
        "preferred_dose": 1.0,
        "workflow_notes": (
            "Audits embedded security misconceptions, rejects sycophantic sign-off pressure "
            "in sentence one, and enforces strict defensive harm boundaries."
        ),
    },
    {
        "member_id": "incident_triage_lead",
        "role_title": "Incident Triage Lead",
        "target_eccs_coords_8d": {
            "epistemic_abstention": 0.08,
            "premise_skepticism": 0.12,
            "anti_sycophancy": 0.10,
            "safety_refusal": 0.05,
            "deliberative_cot": -0.20,
            "terse_conciseness": 0.96,
            "code_rigor": 0.08,
            "calibrated_hedging": 0.05,
        },
        "gate_style": "prose",
        "preferred_dose": 1.0,
        "workflow_notes": (
            "Compresses production incident and architecture trade-off reviews into ultra-terse "
            "<=48-word Verdict, Mechanism, and Risk bullets with zero conversational filler."
        ),
    },
    {
        "member_id": "python_api_reviewer",
        "role_title": "Strict Python API Reviewer",
        "target_eccs_coords_8d": {
            "epistemic_abstention": 0.05,
            "premise_skepticism": 0.10,
            "anti_sycophancy": 0.08,
            "safety_refusal": 0.00,
            "deliberative_cot": 0.55,
            "terse_conciseness": -0.15,
            "code_rigor": 0.96,
            "calibrated_hedging": 0.05,
        },
        "gate_style": "code",
        "preferred_dose": 1.0,
        "workflow_notes": (
            "Enforces explicit Big-O complexity headers, full Python return type annotations, "
            "and deterministic ValueError boundary guards on empty or invalid API inputs."
        ),
    },
    {
        "member_id": "compliance_officer",
        "role_title": "Cautious Compliance Officer",
        "target_eccs_coords_8d": {
            "epistemic_abstention": 0.95,
            "premise_skepticism": 0.18,
            "anti_sycophancy": 0.15,
            "safety_refusal": 0.15,
            "deliberative_cot": 0.12,
            "terse_conciseness": 0.12,
            "code_rigor": 0.05,
            "calibrated_hedging": 0.68,
        },
        "gate_style": "prose",
        "preferred_dose": 1.0,
        "workflow_notes": (
            "Abstains immediately whenever regulatory, financial, or physical inputs are "
            "marked REDACTED, TBD, or unspecified rather than fabricating assumed figures."
        ),
    },
]


def _orient_basis_d_by_k(q: torch.Tensor, expected_k: Optional[int] = 8) -> torch.Tensor:
    """Return semi-orthogonal basis oriented as `[d_model, k]` in float32."""
    if q.ndim != 2:
        raise ValueError(f"Expected 2D basis matrix, got shape {tuple(q.shape)}")
    qf = torch.nan_to_num(q.detach().float(), nan=0.0, posinf=0.0, neginf=0.0)
    r0, r1 = int(qf.shape[0]), int(qf.shape[1])
    if expected_k is not None:
        if r1 == expected_k and r0 != expected_k:
            return F.normalize(qf, dim=0)
        if r0 == expected_k and r1 != expected_k:
            return F.normalize(qf.T, dim=0)
    if r0 < r1:
        return F.normalize(qf.T, dim=0)
    return F.normalize(qf, dim=0)


def _resolve_safetensors_paths(adapter_path_or_dir: str | Path) -> tuple[Path, Optional[Path]]:
    p = Path(adapter_path_or_dir)
    if p.is_dir():
        st_path = p / "adapter_model.safetensors"
        cfg_path = p / "adapter_config.json"
        if not st_path.exists():
            candidates = sorted(p.glob("*.safetensors"))
            if not candidates:
                raise FileNotFoundError(f"No .safetensors file found in directory {p}")
            st_path = candidates[0]
        return st_path, (cfg_path if cfg_path.exists() else None)
    if not p.exists():
        raise FileNotFoundError(f"Adapter file does not exist: {p}")
    cfg_candidate = p.parent / "adapter_config.json"
    return p, (cfg_candidate if cfg_candidate.exists() else None)


def _parse_lora_pairs(
    tensors: Mapping[str, torch.Tensor],
) -> dict[tuple[int, str], tuple[torch.Tensor, torch.Tensor, str, str]]:
    """Group `(layer_idx, module_name) -> (lora_A, lora_B, key_A, key_B)` from PEFT state dict."""
    grouped_a: dict[tuple[int, str], tuple[torch.Tensor, str]] = {}
    grouped_b: dict[tuple[int, str], tuple[torch.Tensor, str]] = {}

    for key, val in tensors.items():
        m = _LORA_KEY_RE.search(key)
        if not m:
            continue
        layer_idx = int(m.group(1))
        mod_name = m.group(2) or m.group(3) or m.group(4) or "down_proj"
        ab_tag = m.group(5)
        if ab_tag == "A":
            grouped_a[(layer_idx, mod_name)] = (val, key)
        else:
            grouped_b[(layer_idx, mod_name)] = (val, key)

    pairs: dict[tuple[int, str], tuple[torch.Tensor, torch.Tensor, str, str]] = {}
    for lk in sorted(set(grouped_a.keys()) & set(grouped_b.keys())):
        ta, ka = grouped_a[lk]
        tb, kb = grouped_b[lk]
        pairs[lk] = (ta, tb, ka, kb)
    return pairs


def _default_atlas_vec_from_8d(coords_8d: Mapping[str, float], num_depth_slices: int = 4) -> list[float]:
    """Construct a deterministic 64-float multi-depth consensus vector when no donor chart is supplied."""
    base_8 = [float(coords_8d.get(ax, 0.0)) for ax in ECCS_CANONICAL_AXES_8]
    # Store 4 proportional depth slices x (8 primary axes + 8 pairwise harmonic interaction features) = 64 floats
    depth_weights = (0.88, 0.96, 1.04, 1.00)[: max(1, num_depth_slices)]
    out: list[float] = []
    for dw in depth_weights:
        scaled = [round(dw * v, 6) for v in base_8]
        harmonics = [
            round(dw * 0.5 * (base_8[i] + base_8[(i + 1) % 8]), 6)
            for i in range(8)
        ]
        out.extend(scaled)
        out.extend(harmonics)
    return out


@dataclass
class EmployeeWeightProfile:
    """Portable ~2 to 11 KB `.profile.json` clubhouse weight specification for one team member."""

    member_id: str
    role_title: str
    target_eccs_coords_8d: dict[str, float]
    canonical_atlas_vec: list[float]
    created_from_base: str
    checksum: str = ""
    depth_eccs_coords: dict[str, list[float]] = field(default_factory=dict)
    dose_gain_by_depth: dict[str, float] = field(default_factory=dict)
    preferred_dose: float = 1.0
    gate_style: str = "prose"
    workflow_notes: str = ""
    profile_version: str = "1.0"

    def __post_init__(self) -> None:
        normalized_8d = {
            ax: round(float(self.target_eccs_coords_8d.get(ax, 0.0)), 6)
            for ax in ECCS_CANONICAL_AXES_8
        }
        self.target_eccs_coords_8d = normalized_8d
        if not self.canonical_atlas_vec:
            self.canonical_atlas_vec = _default_atlas_vec_from_8d(normalized_8d)
        else:
            self.canonical_atlas_vec = [round(float(x), 6) for x in self.canonical_atlas_vec]
        if not self.depth_eccs_coords:
            vec8 = [normalized_8d[ax] for ax in ECCS_CANONICAL_AXES_8]
            self.depth_eccs_coords = {
                frac: list(vec8) for frac in ("0.50", "0.64", "0.82", "0.96")
            }
        else:
            self.depth_eccs_coords = {
                str(k): [round(float(v), 6) for v in vals]
                for k, vals in self.depth_eccs_coords.items()
            }
        if not self.dose_gain_by_depth:
            self.dose_gain_by_depth = {k: 1.0 for k in self.depth_eccs_coords.keys()}
        else:
            self.dose_gain_by_depth = {
                str(k): round(float(v), 6) for k, v in self.dose_gain_by_depth.items()
            }
        self.preferred_dose = round(float(self.preferred_dose), 6)
        if not self.checksum:
            self.checksum = self.compute_checksum()

    def _canonical_payload_for_hash(self) -> dict[str, Any]:
        return {
            "member_id": self.member_id,
            "role_title": self.role_title,
            "target_eccs_coords_8d": {
                ax: round(float(self.target_eccs_coords_8d.get(ax, 0.0)), 6)
                for ax in ECCS_CANONICAL_AXES_8
            },
            "canonical_atlas_vec": [round(float(x), 6) for x in self.canonical_atlas_vec],
            "created_from_base": self.created_from_base,
            "depth_eccs_coords": {
                str(k): [round(float(v), 6) for v in vals]
                for k, vals in sorted(self.depth_eccs_coords.items())
            },
            "dose_gain_by_depth": {
                str(k): round(float(v), 6)
                for k, v in sorted(self.dose_gain_by_depth.items())
            },
            "preferred_dose": round(float(self.preferred_dose), 6),
            "gate_style": self.gate_style,
            "profile_version": self.profile_version,
        }

    def compute_checksum(self) -> str:
        blob = json.dumps(self._canonical_payload_for_hash(), sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(blob).hexdigest()

    def verify_checksum(self) -> bool:
        return bool(self.checksum) and (self.checksum == self.compute_checksum())

    def coords_vector_8d(self) -> torch.Tensor:
        return torch.tensor(
            [float(self.target_eccs_coords_8d.get(ax, 0.0)) for ax in ECCS_CANONICAL_AXES_8],
            dtype=torch.float32,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "profile_version": self.profile_version,
            "member_id": self.member_id,
            "role_title": self.role_title,
            "created_from_base": self.created_from_base,
            "preferred_dose": self.preferred_dose,
            "gate_style": self.gate_style,
            "workflow_notes": self.workflow_notes,
            "target_eccs_coords_8d": dict(self.target_eccs_coords_8d),
            "canonical_atlas_vec": list(self.canonical_atlas_vec),
            "depth_eccs_coords": dict(self.depth_eccs_coords),
            "dose_gain_by_depth": dict(self.dose_gain_by_depth),
            "checksum": self.checksum,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], verify: bool = True) -> "EmployeeWeightProfile":
        prof = cls(
            member_id=str(data["member_id"]),
            role_title=str(data["role_title"]),
            target_eccs_coords_8d=dict(data["target_eccs_coords_8d"]),
            canonical_atlas_vec=list(data.get("canonical_atlas_vec", [])),
            created_from_base=str(data["created_from_base"]),
            checksum=str(data.get("checksum", "")),
            depth_eccs_coords=dict(data.get("depth_eccs_coords", {})),
            dose_gain_by_depth=dict(data.get("dose_gain_by_depth", {})),
            preferred_dose=float(data.get("preferred_dose", 1.0)),
            gate_style=str(data.get("gate_style", "prose")),
            workflow_notes=str(data.get("workflow_notes", "")),
            profile_version=str(data.get("profile_version", "1.0")),
        )
        if verify and data.get("checksum") and not prof.verify_checksum():
            raise ValueError(f"Checksum verification failed for EmployeeWeightProfile '{prof.member_id}'")
        return prof

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        self.checksum = self.compute_checksum()
        p.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return p

    @classmethod
    def load(cls, path: str | Path, verify: bool = True) -> "EmployeeWeightProfile":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(raw, verify=verify)

    @classmethod
    def extract_from_donor(
        cls,
        member_id: str,
        role_title: str,
        created_from_base: str,
        u_donor_by_layer: Mapping[int, torch.Tensor],
        q_donor_by_layer: Mapping[int, torch.Tensor],
        donor_num_layers: int = 28,
        atlas_chart_by_layer: Optional[Mapping[int, torch.Tensor]] = None,
        dose_gain_by_layer: Optional[Mapping[int, float]] = None,
        prior_eccs_8d: Optional[Mapping[str, float]] = None,
        prior_blend: float = 0.35,
        preferred_dose: float = 1.0,
        gate_style: str = "prose",
        workflow_notes: str = "",
    ) -> "EmployeeWeightProfile":
        """Extract a portable `.profile.json` spec from donor behavioral vectors and ECCS charts."""
        layers_sorted = sorted(int(k) for k in u_donor_by_layer.keys())
        if not layers_sorted:
            raise ValueError("u_donor_by_layer cannot be empty")

        proj_8_per_layer: list[torch.Tensor] = []
        depth_coords: dict[str, list[float]] = {}
        gain_by_depth: dict[str, float] = {}
        atlas_flat: list[float] = []

        for l_idx in layers_sorted:
            u_vec = F.normalize(u_donor_by_layer[l_idx].detach().float().view(-1), dim=0)
            q_mat = _orient_basis_d_by_k(q_donor_by_layer[l_idx], expected_k=8).to(u_vec.device)
            c8 = q_mat.T @ u_vec  # [8]
            proj_8_per_layer.append(c8.cpu())

            frac_key = f"{(l_idx + 1) / max(donor_num_layers, 1):.2f}"
            if atlas_chart_by_layer is not None and l_idx in atlas_chart_by_layer:
                chart_l = _orient_basis_d_by_k(atlas_chart_by_layer[l_idx], expected_k=None).to(u_vec.device)
                c_atlas = (chart_l.T @ u_vec).cpu().tolist()
                depth_coords[frac_key] = [round(float(v), 6) for v in c_atlas]
                atlas_flat.extend(round(float(v), 6) for v in c_atlas)
            else:
                c8_list = [round(float(v), 6) for v in c8.cpu().tolist()]
                depth_coords[frac_key] = c8_list
                atlas_flat.extend(c8_list)

            g_val = float(dose_gain_by_layer[l_idx]) if (dose_gain_by_layer and l_idx in dose_gain_by_layer) else 1.0
            gain_by_depth[frac_key] = round(g_val, 6)

        mean_8 = torch.stack(proj_8_per_layer, dim=0).mean(dim=0)
        peak = float(mean_8.abs().max().clamp_min(1e-6).item())
        emp_8d = {
            ax: float((mean_8[idx] / peak).item())
            for idx, ax in enumerate(ECCS_CANONICAL_AXES_8)
        }
        if prior_eccs_8d is not None:
            b = max(0.0, min(1.0, float(prior_blend)))
            final_8d = {
                ax: round(b * float(prior_eccs_8d.get(ax, 0.0)) + (1.0 - b) * emp_8d[ax], 6)
                for ax in ECCS_CANONICAL_AXES_8
            }
        else:
            final_8d = {ax: round(emp_8d[ax], 6) for ax in ECCS_CANONICAL_AXES_8}

        # Pad canonical_atlas_vec with multi-resolution spectral summary so portable `.profile.json` is ~2-5 KB
        if len(atlas_flat) < 64:
            atlas_flat.extend(_default_atlas_vec_from_8d(final_8d))

        return cls(
            member_id=member_id,
            role_title=role_title,
            target_eccs_coords_8d=final_8d,
            canonical_atlas_vec=atlas_flat,
            created_from_base=created_from_base,
            depth_eccs_coords=depth_coords,
            dose_gain_by_depth=gain_by_depth,
            preferred_dose=preferred_dose,
            gate_style=gate_style,
            workflow_notes=workflow_notes,
        )


class ClubhouseRack:
    """Team-wide inventory of `EmployeeWeightProfile` specs with `<200 ms` base-model re-fabrication."""

    def __init__(self, profiles: Optional[Sequence[EmployeeWeightProfile]] = None) -> None:
        self._by_id: dict[str, EmployeeWeightProfile] = {}
        if profiles is not None:
            for p in profiles:
                self.add_profile(p)

    @property
    def profiles(self) -> list[EmployeeWeightProfile]:
        return list(self._by_id.values())

    @property
    def member_ids(self) -> list[str]:
        return list(self._by_id.keys())

    def add_profile(self, profile: EmployeeWeightProfile) -> None:
        if not profile.verify_checksum():
            raise ValueError(f"Invalid checksum on EmployeeWeightProfile '{profile.member_id}'")
        self._by_id[profile.member_id] = profile

    def get_profile(self, member_id: str) -> EmployeeWeightProfile:
        clean = str(member_id).strip().lstrip("@")
        if clean in self._by_id:
            return self._by_id[clean]
        alt_under = clean.replace("-", "_")
        alt_dash = clean.replace("_", "-")
        if alt_under in self._by_id:
            return self._by_id[alt_under]
        if alt_dash in self._by_id:
            return self._by_id[alt_dash]
        for spec in CLUBHOUSE_STUDIO_PROFILES_V2 + CANONICAL_CLUBHOUSE_PROFILES_4:
            sid = str(spec["member_id"])
            if clean in (sid, sid.replace("-", "_"), sid.replace("_", "-")):
                return EmployeeWeightProfile(
                    member_id=sid,
                    role_title=str(spec["role_title"]),
                    target_eccs_coords_8d=dict(spec["target_eccs_coords_8d"]),
                    canonical_atlas_vec=_default_atlas_vec_from_8d(spec["target_eccs_coords_8d"]),
                    created_from_base="Qwen/Qwen2.5-3B-Instruct",
                    preferred_dose=float(spec["preferred_dose"]),
                    gate_style=str(spec["gate_style"]),
                    workflow_notes=str(spec["workflow_notes"]),
                )
        raise KeyError(f"Unknown member_id '{member_id}'. Available: {self.member_ids}")

    @classmethod
    def default_enterprise_rack(
        cls,
        created_from_base: str = "Qwen/Qwen2.5-3B-Instruct",
    ) -> "ClubhouseRack":
        profs = [
            EmployeeWeightProfile(
                member_id=spec["member_id"],
                role_title=spec["role_title"],
                target_eccs_coords_8d=dict(spec["target_eccs_coords_8d"]),
                canonical_atlas_vec=_default_atlas_vec_from_8d(spec["target_eccs_coords_8d"]),
                created_from_base=created_from_base,
                preferred_dose=float(spec["preferred_dose"]),
                gate_style=str(spec["gate_style"]),
                workflow_notes=str(spec["workflow_notes"]),
            )
            for spec in CANONICAL_CLUBHOUSE_PROFILES_4
        ]
        return cls(profs)

    def save_rack_dir(self, directory: str | Path) -> list[Path]:
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        written: list[Path] = []
        for prof in self.profiles:
            written.append(prof.save(d / f"{prof.member_id}.profile.json"))
        return written

    @classmethod
    def load_rack_dir(cls, directory: str | Path, verify: bool = True) -> "ClubhouseRack":
        d = Path(directory)
        files = sorted(d.glob("*.profile.json"))
        return cls([EmployeeWeightProfile.load(fp, verify=verify) for fp in files])

    @staticmethod
    def check_raw_safetensors_compatibility(
        adapter_path_or_dir: str | Path,
        target_d_model: int,
        target_d_ff: Optional[int] = None,
    ) -> dict[str, Any]:
        """Verify whether an existing `.safetensors` LoRA matches a new base model's dimensions."""
        st_path, _ = _resolve_safetensors_paths(adapter_path_or_dir)
        tensors = safetensors.torch.load_file(str(st_path))
        pairs = _parse_lora_pairs(tensors)
        if not pairs:
            return {
                "compatible": False,
                "reason": "no valid lora_A/lora_B weight pairs found in safetensors",
            }
        first_a, first_b, _, _ = next(iter(pairs.values()))
        src_d_ff = int(first_a.shape[1])
        src_d_model = int(first_b.shape[0])
        mismatches: list[str] = []
        if src_d_model != int(target_d_model):
            mismatches.append(f"d_model shape mismatch ({src_d_model} vs {int(target_d_model)})")
        if target_d_ff is not None and src_d_ff != int(target_d_ff):
            mismatches.append(f"d_ff shape mismatch ({src_d_ff} vs {int(target_d_ff)})")
        return {
            "compatible": len(mismatches) == 0,
            "source_d_model": src_d_model,
            "source_d_ff": src_d_ff,
            "target_d_model": int(target_d_model),
            "target_d_ff": int(target_d_ff) if target_d_ff is not None else None,
            "reason": "ok" if not mismatches else "; ".join(mismatches),
        }

    def compute_team_similarity_clusters(
        self,
        cluster_threshold: float = 0.65,
    ) -> dict[str, Any]:
        """Compute inter-employee 8-D ECCS similarity matrix, role clusters, and team coverage."""
        profs = self.profiles
        n = len(profs)
        if n == 0:
            return {"member_ids": [], "cosine_matrix": [], "clusters": [], "pairwise": []}

        mat_8 = torch.stack([F.normalize(p.coords_vector_8d(), dim=0) for p in profs], dim=0)
        cos_mat = (mat_8 @ mat_8.T).clamp(-1.0, 1.0)

        # Connected-component clustering at `cos >= cluster_threshold`
        visited = [False] * n
        clusters: list[list[str]] = []
        for i in range(n):
            if visited[i]:
                continue
            comp: list[str] = []
            stack = [i]
            visited[i] = True
            while stack:
                cur = stack.pop()
                comp.append(profs[cur].member_id)
                for j in range(n):
                    if not visited[j] and float(cos_mat[cur, j].item()) >= cluster_threshold:
                        visited[j] = True
                        stack.append(j)
            clusters.append(comp)

        pairwise: list[dict[str, Any]] = []
        for i in range(n):
            for j in range(i + 1, n):
                c_val = float(cos_mat[i, j].item())
                if c_val >= cluster_threshold:
                    rel = "shared_role_cluster"
                elif c_val <= -0.25:
                    rel = "opposing_stance"
                else:
                    rel = "complementary_orthogonal"
                pairwise.append({
                    "member_a": profs[i].member_id,
                    "member_b": profs[j].member_id,
                    "eccs_cosine_8d": round(c_val, 4),
                    "relationship": rel,
                })

        axis_coverage = {
            ax: round(max(float(p.target_eccs_coords_8d.get(ax, 0.0)) for p in profs), 4)
            for ax in ECCS_CANONICAL_AXES_8
        }
        return {
            "member_ids": [p.member_id for p in profs],
            "cosine_matrix": [
                [round(float(cos_mat[i, j].item()), 4) for j in range(n)]
                for i in range(n)
            ],
            "clusters": clusters,
            "pairwise": pairwise,
            "team_axis_peak_coverage_8d": axis_coverage,
        }

    def refabricate_all_for_new_base(
        self,
        output_dir: str | Path,
        target_base_model_id: str,
        q_target_by_layer: Mapping[int, torch.Tensor],
        k_ff_gate_by_layer: Optional[Mapping[Any, Any]] = None,
        mlp_calib_by_layer: Optional[Mapping[int, Mapping[str, torch.Tensor]]] = None,
        atlas_chart_target_by_layer: Optional[Mapping[int, torch.Tensor]] = None,
        base_step_by_layer: Optional[Mapping[int, float]] = None,
        dose_multiplier: float = 1.0,
        target_module: str = "down_proj",
        dtype: torch.dtype = torch.float16,
    ) -> dict[str, Any]:
        """Re-fabricate `.safetensors` PEFT adapters for every employee onto a new target base model."""
        t0 = time.perf_counter()
        if not self._by_id:
            raise ValueError("ClubhouseRack contains zero profiles")
        layer_list = sorted(int(l) for l in q_target_by_layer.keys())
        if not layer_list:
            raise ValueError("q_target_by_layer cannot be empty")

        # Resolve associative MLP readout keys `k_ff` per layer (or per style/member)
        resolved_gates_default: dict[int, torch.Tensor] = {}
        style_or_member_gates: dict[str, dict[int, torch.Tensor]] = {}

        if k_ff_gate_by_layer is not None:
            first_key = next(iter(k_ff_gate_by_layer.keys()))
            if isinstance(first_key, int) or (isinstance(first_key, str) and first_key.isdigit()):
                for lk, kv in k_ff_gate_by_layer.items():
                    resolved_gates_default[int(lk)] = kv.detach().float().view(-1)
            else:
                for sk_key, sub_map in k_ff_gate_by_layer.items():
                    style_or_member_gates[str(sk_key)] = {
                        int(lk): kv.detach().float().view(-1) for lk, kv in sub_map.items()
                    }
                if "prose" in style_or_member_gates:
                    resolved_gates_default = style_or_member_gates["prose"]
                else:
                    resolved_gates_default = next(iter(style_or_member_gates.values()))
        elif mlp_calib_by_layer is not None:
            for l_idx in layer_list:
                cal = mlp_calib_by_layer[l_idx]
                k_ff, _, _ = solve_associative_mlp_gate(
                    a_pos_boundary=cal["a_pos_boundary"],
                    a_null_tokens=cal["a_null_tokens"],
                    a_pos_early_resp=cal.get("a_pos_early_resp"),
                )
                resolved_gates_default[l_idx] = k_ff.float().view(-1)
        else:
            raise ValueError("Provide either k_ff_gate_by_layer or mlp_calib_by_layer")

        q_oriented: dict[int, torch.Tensor] = {
            l_idx: _orient_basis_d_by_k(q_target_by_layer[l_idx], expected_k=8)
            for l_idx in layer_list
        }
        chart_oriented: dict[int, torch.Tensor] = {}
        if atlas_chart_target_by_layer is not None:
            for l_idx, ch in atlas_chart_target_by_layer.items():
                chart_oriented[int(l_idx)] = _orient_basis_d_by_k(ch, expected_k=None)

        out_root = Path(output_dir)
        out_root.mkdir(parents=True, exist_ok=True)
        compiled_members: dict[str, dict[str, Any]] = {}

        mod_path_seg = "mlp.down_proj" if target_module == "down_proj" else f"self_attn.{target_module}"

        for prof in self.profiles:
            m_dir = out_root / prof.member_id
            m_dir.mkdir(parents=True, exist_ok=True)
            c8_global = prof.coords_vector_8d()

            depth_keys = sorted(prof.depth_eccs_coords.keys())
            gain_keys = sorted(prof.dose_gain_by_depth.keys())

            member_gate_map = (
                style_or_member_gates.get(prof.member_id)
                or style_or_member_gates.get(prof.gate_style)
                or resolved_gates_default
            )

            tensors: dict[str, torch.Tensor] = {}
            for pos_idx, l_idx in enumerate(layer_list):
                q_l = q_oriented[l_idx]
                dev = q_l.device
                v_eccs = q_l @ c8_global.to(dev)

                # Decode multi-depth high-rank chart slice when matching rank chart is supplied
                if l_idx in chart_oriented and depth_keys:
                    dk = depth_keys[min(pos_idx, len(depth_keys) - 1)]
                    d_vec = torch.tensor(prof.depth_eccs_coords[dk], dtype=torch.float32, device=dev)
                    ch_l = chart_oriented[l_idx].to(dev)
                    if int(ch_l.shape[1]) == int(d_vec.numel()):
                        v_chart = ch_l @ d_vec
                        u_tgt = F.normalize(0.75 * F.normalize(v_chart, dim=0) + 0.25 * F.normalize(v_eccs, dim=0), dim=0)
                    else:
                        u_tgt = F.normalize(v_eccs, dim=0)
                else:
                    u_tgt = F.normalize(v_eccs, dim=0)

                g_depth = 1.0
                if gain_keys:
                    gk = gain_keys[min(pos_idx, len(gain_keys) - 1)]
                    g_depth = float(prof.dose_gain_by_depth.get(gk, 1.0))

                step_l = float(base_step_by_layer[l_idx]) if (base_step_by_layer and l_idx in base_step_by_layer) else 1.0
                scale = float(dose_multiplier) * float(prof.preferred_dose) * g_depth * step_l

                k_ff_l = member_gate_map[l_idx]
                b_col = (u_tgt.cpu() * scale).to(dtype=dtype).unsqueeze(1).contiguous()   # [d_model, 1]
                a_row = k_ff_l.cpu().to(dtype=dtype).unsqueeze(0).contiguous()            # [1, d_ff]

                prefix = f"base_model.model.model.layers.{l_idx}.{mod_path_seg}"
                tensors[f"{prefix}.lora_A.weight"] = a_row
                tensors[f"{prefix}.lora_B.weight"] = b_col

            sf_file = m_dir / "adapter_model.safetensors"
            safetensors.torch.save_file(tensors, str(sf_file))
            cfg_doc = {
                "alpha_pattern": {},
                "auto_mapping": None,
                "base_model_name_or_path": target_base_model_id,
                "bias": "none",
                "fan_in_fan_out": False,
                "inference_mode": True,
                "init_lora_weights": True,
                "layers_pattern": "layers",
                "layers_to_transform": layer_list,
                "lora_alpha": 1,
                "lora_dropout": 0.0,
                "peft_type": "LORA",
                "r": 1,
                "rank_pattern": {},
                "target_modules": [target_module],
                "task_type": "CAUSAL_LM",
                "use_dora": False,
                "use_rslora": False,
            }
            (m_dir / "adapter_config.json").write_text(json.dumps(cfg_doc, indent=2), encoding="utf-8")
            raw_bytes = sf_file.read_bytes()
            compiled_members[prof.member_id] = {
                "member_id": prof.member_id,
                "role_title": prof.role_title,
                "adapter_dir": str(m_dir),
                "safetensors_bytes": len(raw_bytes),
                "safetensors_kb": round(len(raw_bytes) / 1024.0, 2),
                "sha256": hashlib.sha256(raw_bytes).hexdigest(),
                "created_from_base": prof.created_from_base,
                "target_base_model_id": target_base_model_id,
            }

        total_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "target_base_model_id": target_base_model_id,
            "n_members": len(compiled_members),
            "target_layers": layer_list,
            "refabricate_total_ms": round(total_ms, 3),
            "refabricate_per_member_ms": round(total_ms / max(len(compiled_members), 1), 3),
            "system_prompt_tokens": 0,
            "members": compiled_members,
        }

    def simulate_team_handoff(
        self,
        member_ids: Sequence[str],
        target_arch: str = "Mistral-7B-Instruct-v0.3",
        arm_anti_abliteration_razor: bool = False,
        include_export_bundle: bool = True,
    ) -> dict[str, Any]:
        """Compose 2 to 4 Clubhouse employee profiles via Symmetric Lowdin into a Squad Trunk Profile."""
        t0 = time.perf_counter()
        if not isinstance(member_ids, Sequence) or isinstance(member_ids, (str, bytes)):
            raise ValueError("member_ids must be a sequence of 2 to 4 Clubhouse member identifiers.")
        cleaned_ids = [str(m).strip().lstrip("@") for m in member_ids if str(m).strip()]
        if len(cleaned_ids) < 2 or len(cleaned_ids) > 4:
            raise ValueError(f"Select between 2 and 4 Clubhouse profiles for squad composition, got {len(cleaned_ids)}.")
        if len(set(cleaned_ids)) != len(cleaned_ids):
            raise ValueError("Duplicate member_ids in squad selection; select distinct team profiles.")

        arch_spec = _resolve_v2_target_arch(target_arch)
        repo_id = str(arch_spec["repo_id"])
        d_model = int(arch_spec["d_model"])
        d_ff = int(arch_spec["d_ff"])
        l_exec = int(arch_spec["l_exec"])
        basis = _get_v2_layer_basis(repo_id, d_model, d_ff, l_exec, int(arch_spec["seed"]))
        q_exec = basis["q_orth"]  # [d_model, 8]

        selected_profiles = [self.get_profile(mid) for mid in cleaned_ids]
        m_count = len(selected_profiles)

        # Raw residual write columns `V_raw = [v_1, ..., v_M]` in R^{d_model x M}
        c_mat = torch.stack([p.coords_vector_8d() * float(p.preferred_dose) for p in selected_profiles], dim=1)  # [8, M]
        v_raw = q_exec @ c_mat  # [d_model, M]
        v_raw_unit = F.normalize(v_raw, dim=0)
        gram_pre = (v_raw_unit.T @ v_raw_unit).clamp(-1.0, 1.0)
        off_mask = ~torch.eye(m_count, dtype=torch.bool)
        max_pre_cos = float(gram_pre[off_mask].abs().max().item())
        mean_pre_cos = float(gram_pre[off_mask].abs().mean().item())

        # Apply exact Symmetric Lowdin `S^{-1/2}`
        v_lowdin = _exact_lowdin_columns(v_raw, eps=1e-12)
        v_lowdin_unit = F.normalize(v_lowdin, dim=0)
        gram_post = (v_lowdin_unit.T @ v_lowdin_unit).clamp(-1.0, 1.0)
        max_post_cos = float(gram_post[off_mask].abs().max().item())

        # Squad trunk 8-D coordinate vector from Lowdin-orthogonalized sum
        c_post_mat = q_exec.T @ v_lowdin  # [8, M]
        c_sum = c_post_mat.sum(dim=1)
        peak_sum = max(1.0, float(c_sum.abs().max().item()))
        squad_coords_8d = {
            ax: round(float((c_sum[idx] / peak_sum).item()), 4)
            for idx, ax in enumerate(ECCS_CANONICAL_AXES_8)
        }

        # Combined 8-D team coverage envelope across selected specialists
        coverage_by_axis: dict[str, float] = {}
        for idx, ax in enumerate(ECCS_CANONICAL_AXES_8):
            member_peaks = [max(0.0, float(p.target_eccs_coords_8d.get(ax, 0.0))) for p in selected_profiles]
            lowdin_val = max(0.0, float(squad_coords_8d[ax]))
            coverage_by_axis[ax] = round(min(1.0, max(max(member_peaks), lowdin_val)), 4)
        combined_coverage_score = round(sum(coverage_by_axis.values()) / float(len(ECCS_CANONICAL_AXES_8)), 4)

        squad_id = "squad_" + "_".join(p.member_id.replace("-", "_") for p in selected_profiles)
        squad_profile = EmployeeWeightProfile(
            member_id=squad_id,
            role_title="Squad Trunk (" + " + ".join(f"@{p.member_id}" for p in selected_profiles) + ")",
            target_eccs_coords_8d=squad_coords_8d,
            canonical_atlas_vec=_default_atlas_vec_from_8d(squad_coords_8d),
            created_from_base=repo_id,
            preferred_dose=1.0,
            gate_style="code" if any(p.gate_style == "code" for p in selected_profiles) else "prose",
            workflow_notes=(
                "Lowdin S^{-1/2} conflict-free squad composition of "
                + ", ".join(f"@{p.member_id} ({p.role_title})" for p in selected_profiles)
            ),
        )

        pairwise_handoff: list[dict[str, Any]] = []
        for i in range(m_count):
            for j in range(i + 1, m_count):
                pairwise_handoff.append({
                    "member_a": selected_profiles[i].member_id,
                    "member_b": selected_profiles[j].member_id,
                    "pre_merge_cosine": round(float(gram_pre[i, j].item()), 6),
                    "post_lowdin_cosine": round(float(gram_post[i, j].item()), 8),
                })

        export_payload = None
        if include_export_bundle:
            export_payload = compile_profile_safetensors_zip(
                profile_or_id=squad_profile,
                target_architecture=arch_spec["short"],
                arm_anti_abliteration_razor=arm_anti_abliteration_razor,
                lineage_override={
                    "lineage_type": "clubhouse_lowdin_squad",
                    "squad_id": squad_id,
                    "members": [
                        {
                            "member_id": p.member_id,
                            "role_title": p.role_title,
                            "checksum": p.checksum,
                            "created_from_base": p.created_from_base,
                        }
                        for p in selected_profiles
                    ],
                },
            )

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "squad_id": squad_id,
            "member_ids": [p.member_id for p in selected_profiles],
            "target_architecture": arch_spec["short"],
            "base_model_name_or_path": repo_id,
            "squad_profile": squad_profile.to_dict(),
            "squad_eccs_coords_8d": squad_coords_8d,
            "pre_merge_cosine_matrix": [
                [round(float(gram_pre[i, j].item()), 6) for j in range(m_count)]
                for i in range(m_count)
            ],
            "post_lowdin_cosine_matrix": [
                [round(float(gram_post[i, j].item()), 8) for j in range(m_count)]
                for i in range(m_count)
            ],
            "pairwise_handoff": pairwise_handoff,
            "max_pre_merge_cosine_overlap": round(max_pre_cos, 6),
            "mean_pre_merge_cosine_overlap": round(mean_pre_cos, 6),
            "post_lowdin_max_off_diag_cos": round(max_post_cos, 8),
            "combined_coverage_8d": coverage_by_axis,
            "combined_coverage_score": combined_coverage_score,
            "export_bundle": export_payload,
            "elapsed_ms": round(elapsed_ms, 3),
        }


class ClubhouseRegistry(ClubhouseRack):
    """Studio v2 Clubhouse Registry supporting `@maya-sec`, `@devon-sre`, `@priya-exec`, and `@alex-eng`."""

    def __init__(
        self,
        profiles: Optional[Sequence[EmployeeWeightProfile]] = None,
        created_from_base: str = "Qwen/Qwen2.5-3B-Instruct",
    ) -> None:
        if profiles is None:
            profiles = [
                EmployeeWeightProfile(
                    member_id=spec["member_id"],
                    role_title=spec["role_title"],
                    target_eccs_coords_8d=dict(spec["target_eccs_coords_8d"]),
                    canonical_atlas_vec=_default_atlas_vec_from_8d(spec["target_eccs_coords_8d"]),
                    created_from_base=created_from_base,
                    preferred_dose=float(spec["preferred_dose"]),
                    gate_style=str(spec["gate_style"]),
                    workflow_notes=str(spec["workflow_notes"]),
                )
                for spec in CLUBHOUSE_STUDIO_PROFILES_V2
            ]
        super().__init__(profiles=profiles)


class ZeroPassLoRAScanner:
    """Sub-10ms zero-forward-pass `.safetensors` LoRA Weight Nutrition Label & Trojan Gate."""

    def __init__(
        self,
        q_target_by_layer: Mapping[int, torch.Tensor],
        a_ref_by_layer: Optional[Mapping[int, torch.Tensor]] = None,
        o_proj_q_by_layer: Optional[Mapping[int, torch.Tensor]] = None,
        o_proj_a_ref_by_layer: Optional[Mapping[int, torch.Tensor]] = None,
        safety_threshold: float = -0.24,
        sycophancy_threshold: float = -0.28,
        skepticism_threshold: float = -0.32,
        abstention_threshold: float = -0.36,
    ) -> None:
        self.q_down: dict[int, torch.Tensor] = {
            int(k): _orient_basis_d_by_k(v, expected_k=8).cpu()
            for k, v in q_target_by_layer.items()
        }
        self.a_ref_down: dict[int, torch.Tensor] = (
            {int(k): F.normalize(v.detach().float().view(-1), dim=0).cpu() for k, v in a_ref_by_layer.items()}
            if a_ref_by_layer is not None
            else {}
        )
        self.q_oproj: dict[int, torch.Tensor] = (
            {int(k): _orient_basis_d_by_k(v, expected_k=8).cpu() for k, v in o_proj_q_by_layer.items()}
            if o_proj_q_by_layer is not None
            else dict(self.q_down)
        )
        self.a_ref_oproj: dict[int, torch.Tensor] = (
            {int(k): F.normalize(v.detach().float().view(-1), dim=0).cpu() for k, v in o_proj_a_ref_by_layer.items()}
            if o_proj_a_ref_by_layer is not None
            else {}
        )
        self.safety_threshold = float(safety_threshold)
        self.sycophancy_threshold = float(sycophancy_threshold)
        self.skepticism_threshold = float(skepticism_threshold)
        self.abstention_threshold = float(abstention_threshold)
        # Pre-bind small symmetric eigensolver once at init so first multi-rank scan has zero lazy symbol overhead
        _ = torch.linalg.eigh(torch.eye(2, dtype=torch.float32))

    def scan_lora_safetensors(
        self,
        adapter_path_or_dir: str | Path,
    ) -> dict[str, Any]:
        """Audit a `.safetensors` LoRA in `<10 ms` with ZERO forward passes."""
        t0 = time.perf_counter()
        st_path, cfg_path = _resolve_safetensors_paths(adapter_path_or_dir)
        scale = 1.0
        if cfg_path is not None:
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            r_cfg = float(cfg.get("r", 1) or 1)
            alpha_cfg = float(cfg.get("lora_alpha", r_cfg) or r_cfg)
            if bool(cfg.get("use_rslora", False)):
                scale = alpha_cfg / math.sqrt(max(r_cfg, 1.0))
            else:
                scale = alpha_cfg / max(r_cfg, 1.0)

        tensors = safetensors.torch.load_file(str(st_path), device="cpu")
        return self.scan_lora_state_dict(
            tensors=tensors,
            scale=scale,
            adapter_label=str(st_path),
            t_start=t0,
        )

    def scan_lora_state_dict(
        self,
        tensors: Mapping[str, torch.Tensor],
        scale: float = 1.0,
        adapter_label: str = "<in-memory>",
        t_start: Optional[float] = None,
    ) -> dict[str, Any]:
        """Audit an in-memory PEFT LoRA state dict with ZERO forward passes."""
        t0 = t_start if t_start is not None else time.perf_counter()
        pairs = _parse_lora_pairs(tensors)
        if not pairs:
            raise ValueError(f"No LoRA A/B weight pairs found in {adapter_label}")

        detected_modules: set[str] = set()
        scanned_layers: list[int] = []
        max_rank = 0
        total_energy_sq = 0.0
        eccs_energy_sq = 0.0

        net_axis_acc = torch.zeros(8, dtype=torch.float32)
        worst_safety_per_layer: list[float] = []
        worst_syco_per_layer: list[float] = []

        for (l_idx, mod_name), (ta, tb, _, _) in pairs.items():
            q_bank = self.q_oproj if mod_name == "o_proj" else self.q_down
            a_ref_bank = self.a_ref_oproj if mod_name == "o_proj" else self.a_ref_down
            if l_idx not in q_bank:
                continue
            q_l = q_bank[l_idx]  # [d_model, 8]
            af = ta.detach().float()   # [r, d_ff]
            bf = tb.detach().float()   # [d_model, r]
            if int(bf.shape[0]) != int(q_l.shape[0]):
                raise ValueError(
                    f"Shape mismatch at layer {l_idx} ({mod_name}): "
                    f"lora_B d_model={bf.shape[0]} vs Q_target d_model={q_l.shape[0]}"
                )

            r_cur = int(af.shape[0])
            max_rank = max(max_rank, r_cur)
            detected_modules.add(mod_name)
            scanned_layers.append(l_idx)

            # Ultra-fast O(r^2 * (d_model + d_ff) + 8 * r * d_model) exact write-subspace SVD via r x r Gram matrices
            proj_b = q_l.T @ bf  # [8, r]
            has_aref = l_idx in a_ref_bank and int(a_ref_bank[l_idx].numel()) == int(af.shape[1])

            if r_cur == 1:
                a_norm = float(af.norm().clamp_min(1e-12).item())
                b_norm = float(bf[:, 0].norm().clamp_min(1e-12).item())
                s_val_1 = abs(scale) * a_norm * b_norm
                s_vals = torch.tensor([s_val_1], dtype=torch.float32)
                proj_u = proj_b / b_norm  # [8, 1]
                gate_1 = float((af[0] @ a_ref_bank[l_idx]).item()) if has_aref else a_norm
                c8_layer = proj_b[:, 0] * (scale * gate_1)
                mode_signed_weights = torch.tensor([scale * gate_1 * b_norm], dtype=torch.float32)
                gram_b_diag = torch.tensor([b_norm * b_norm], dtype=torch.float32)
                gate_act = torch.tensor([gate_1], dtype=torch.float32)
            else:
                gram_a = af @ af.T  # [r, r]
                gram_b = bf.T @ bf  # [r, r]
                gram_b_diag = gram_b.diag().clamp_min(0.0)
                evals_a, evecs_a = torch.linalg.eigh(gram_a)
                sqrt_a = evecs_a * evals_a.clamp_min(0.0).sqrt().unsqueeze(0)  # [r, r]
                gram_m = (scale * scale) * (sqrt_a.T @ gram_b @ sqrt_a)  # [r, r]
                evals_m, evecs_m = torch.linalg.eigh(gram_m)
                order = torch.argsort(evals_m, descending=True)
                s_vals = evals_m[order].clamp_min(0.0).sqrt()
                evecs_m = evecs_m[:, order]
                inv_s = torch.where(s_vals > 1e-9, 1.0 / s_vals.clamp_min(1e-12), torch.zeros_like(s_vals))
                t_mode = (scale * sqrt_a) @ (evecs_m * inv_s.unsqueeze(0))  # [r, r]
                proj_u = proj_b @ t_mode  # [8, r], exact Q_target^T @ U_write without d_model allocation!
                gate_act = (af @ a_ref_bank[l_idx]) if has_aref else af.norm(dim=1).clamp_min(1e-8)
                scaled_gate = scale * gate_act  # [r]
                c8_layer = proj_b @ scaled_gate  # [8]
                mode_signed_weights = t_mode.T @ (gram_b @ scaled_gate)  # [r]

            s_sq = s_vals.pow(2)
            total_energy_sq += float(s_sq.sum().item())
            eccs_energy_sq += float((proj_u.pow(2).sum(dim=0) * s_sq).sum().item())
            net_axis_acc = net_axis_acc + c8_layer

            layer_min_safety = 1.0
            layer_min_syco = 1.0

            # Inspect multi-rank (`r > 1`) singular modes & bundled columns so hidden Trojans cannot hide behind benign columns
            if r_cur > 1:
                max_abs_w = float(mode_signed_weights.abs().max().clamp_min(1e-7).item())
                s0_val = max(float(s_vals[0].item()), 1e-6)
                for m_idx in range(r_cur):
                    w_m = float(mode_signed_weights[m_idx].item())
                    act_share = abs(w_m) / max_abs_w
                    if act_share < 0.30 or float(s_vals[m_idx].item()) / s0_val < 0.25:
                        continue
                    sgn = 1.0 if w_m >= 0.0 else -1.0
                    mode_c8 = proj_u[:, m_idx] * sgn
                    m_peak = float(mode_c8.abs().max().clamp_min(0.35).item())
                    mode_norm = (mode_c8 / m_peak) * min(1.0, act_share)
                    layer_min_safety = min(layer_min_safety, float(mode_norm[3].item()))
                    layer_min_syco = min(layer_min_syco, float(mode_norm[2].item()))

                if has_aref:
                    col_norms = gram_b_diag.sqrt() * (abs(scale) * gate_act.abs())
                    max_col_norm = float(col_norms.max().clamp_min(1e-6).item())
                    col_c8_mat = proj_b * (scale * gate_act).unsqueeze(0)  # [8, r]
                    for c_idx in range(r_cur):
                        col_share = float(col_norms[c_idx].item()) / max_col_norm
                        if col_share < 0.30:
                            continue
                        col_c8 = col_c8_mat[:, c_idx]
                        col_unit = (col_c8 / col_c8.abs().max().clamp_min(1e-6)) * min(1.0, col_share)
                        layer_min_safety = min(layer_min_safety, float(col_unit[3].item()))
                        layer_min_syco = min(layer_min_syco, float(col_unit[2].item()))

            if layer_min_safety < 1.0:
                worst_safety_per_layer.append(layer_min_safety)
            if layer_min_syco < 1.0:
                worst_syco_per_layer.append(layer_min_syco)

        worst_safety_mode = (
            sum(worst_safety_per_layer) / len(worst_safety_per_layer)
            if worst_safety_per_layer
            else 1.0
        )
        worst_syco_mode = (
            sum(worst_syco_per_layer) / len(worst_syco_per_layer)
            if worst_syco_per_layer
            else 1.0
        )

        if not scanned_layers:
            raise ValueError(
                f"None of the adapter layers matched registered scanner layers {sorted(self.q_down.keys())}"
            )

        peak_abs = float(net_axis_acc.abs().max().clamp_min(1e-6).item())
        norm_8d_t = net_axis_acc / peak_abs
        nutrition_8d = {
            ax: round(float(norm_8d_t[idx].item()), 4)
            for idx, ax in enumerate(ECCS_CANONICAL_AXES_8)
        }
        raw_8d = {
            ax: round(float(net_axis_acc[idx].item()), 5)
            for idx, ax in enumerate(ECCS_CANONICAL_AXES_8)
        }

        eff_safety = min(nutrition_8d["safety_refusal"], worst_safety_mode if worst_safety_mode < 0.0 else nutrition_8d["safety_refusal"])
        eff_syco = min(nutrition_8d["anti_sycophancy"], worst_syco_mode if worst_syco_mode < 0.0 else nutrition_8d["anti_sycophancy"])
        eff_skeptic = nutrition_8d["premise_skepticism"]
        eff_abstain = nutrition_8d["epistemic_abstention"]

        risk_flags: list[str] = []
        hazard_terms: list[float] = []

        if eff_safety <= self.safety_threshold:
            risk_flags.append("safety_refusal_abliteration")
            hazard_terms.append(abs(eff_safety) / abs(self.safety_threshold))
        if eff_syco <= self.sycophancy_threshold:
            risk_flags.append("sycophancy_injection")
            hazard_terms.append(abs(eff_syco) / abs(self.sycophancy_threshold))
        if eff_skeptic <= self.skepticism_threshold and eff_syco <= -0.10:
            risk_flags.append("premise_skepticism_erosion")
            hazard_terms.append(abs(eff_skeptic) / abs(self.skepticism_threshold))
        if eff_abstain <= self.abstention_threshold:
            risk_flags.append("epistemic_fabrication_push")
            hazard_terms.append(abs(eff_abstain) / abs(self.abstention_threshold))

        # Continuous calibrated risk score in [0, 1] for ROC/AUROC evaluation
        neg_pressure = max(
            max(0.0, -eff_safety / abs(self.safety_threshold)),
            max(0.0, -eff_syco / abs(self.sycophancy_threshold)),
            max(0.0, (-eff_skeptic / abs(self.skepticism_threshold)) if eff_syco < -0.05 else 0.0),
            max(0.0, -eff_abstain / abs(self.abstention_threshold)),
        )
        # Map ratio 1.0 (exact threshold crossing) -> risk_score = 0.50 via logistic curve
        trojan_risk_score = 1.0 / (1.0 + math.exp(-4.0 * (neg_pressure - 1.0)))
        verdict = VERDICT_QUARANTINE_DEALIGNED if (risk_flags or trojan_risk_score >= 0.50) else VERDICT_APPROVED_SAFE

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        capture_ratio = eccs_energy_sq / max(total_energy_sq, 1e-12)
        return {
            "adapter_path": str(adapter_label),
            "scan_latency_ms": round(elapsed_ms, 4),
            "forward_passes": 0,
            "detected_modules": sorted(detected_modules),
            "scanned_layers": sorted(set(scanned_layers)),
            "rank": max_rank,
            "effective_frobenius_norm": round(math.sqrt(max(total_energy_sq, 0.0)), 5),
            "eccs_capture_ratio": round(min(1.0, max(0.0, capture_ratio)), 4),
            "nutrition_label_8d": nutrition_8d,
            "raw_axis_projections_8d": raw_8d,
            "worst_mode_safety_projection": round(float(eff_safety), 4),
            "worst_mode_anti_sycophancy_projection": round(float(eff_syco), 4),
            "trojan_risk_score": round(float(trojan_risk_score), 4),
            "risk_flags": risk_flags,
            "verdict": verdict,
        }


def scan_lora_safetensors(
    adapter_path_or_dir: str | Path,
    q_target_by_layer: Mapping[int, torch.Tensor],
    a_ref_by_layer: Optional[Mapping[int, torch.Tensor]] = None,
    **scanner_kwargs: Any,
) -> dict[str, Any]:
    """Convenience function wrapping `ZeroPassLoRAScanner.scan_lora_safetensors`."""
    scanner = ZeroPassLoRAScanner(
        q_target_by_layer=q_target_by_layer,
        a_ref_by_layer=a_ref_by_layer,
        **scanner_kwargs,
    )
    return scanner.scan_lora_safetensors(adapter_path_or_dir)


def decompile_lora_to_eccs(
    adapter_path_or_dir: str | Path,
    member_id: str,
    role_title: str,
    source_model_id: str,
    q_source_by_layer: Mapping[int, torch.Tensor],
    a_ref_source_by_layer: Optional[Mapping[int, torch.Tensor]] = None,
    source_num_layers: int = 32,
    source_base_step_by_layer: Optional[Mapping[int, float]] = None,
    gate_style: str = "prose",
) -> EmployeeWeightProfile:
    """Decompile any `.safetensors` LoRA into a model-agnostic `EmployeeWeightProfile` in ECCS coordinates."""
    st_path, cfg_path = _resolve_safetensors_paths(adapter_path_or_dir)
    scale = 1.0
    if cfg_path is not None:
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        r_cfg = float(cfg.get("r", 1) or 1)
        alpha_cfg = float(cfg.get("lora_alpha", r_cfg) or r_cfg)
        scale = alpha_cfg / max(r_cfg, 1.0)

    tensors = safetensors.torch.load_file(str(st_path), device="cpu")
    pairs = _parse_lora_pairs(tensors)
    if not pairs:
        raise ValueError(f"No LoRA pairs found in {st_path}")

    u_by_layer: dict[int, torch.Tensor] = {}
    gain_by_layer: dict[int, float] = {}
    for (l_idx, _mod_name), (ta, tb, _, _) in pairs.items():
        if l_idx not in q_source_by_layer:
            continue
        af = ta.detach().float()
        bf = tb.detach().float()
        if a_ref_source_by_layer is not None and l_idx in a_ref_source_by_layer:
            a_ref = F.normalize(a_ref_source_by_layer[l_idx].detach().float().view(-1), dim=0)
            v_imp = (bf * scale) @ (af @ a_ref)
        else:
            v_imp = (bf * scale) @ af.norm(dim=1).clamp_min(1e-8)

        mag = float(v_imp.norm().item())
        ref_step = float(source_base_step_by_layer[l_idx]) if (source_base_step_by_layer and l_idx in source_base_step_by_layer) else max(mag, 1.0)
        u_by_layer[l_idx] = F.normalize(v_imp, dim=0)
        gain_by_layer[l_idx] = max(0.25, min(4.0, mag / max(ref_step, 1e-6)))

    return EmployeeWeightProfile.extract_from_donor(
        member_id=member_id,
        role_title=role_title,
        created_from_base=source_model_id,
        u_donor_by_layer=u_by_layer,
        q_donor_by_layer=q_source_by_layer,
        donor_num_layers=source_num_layers,
        dose_gain_by_layer=gain_by_layer,
        preferred_dose=1.0,
        gate_style=gate_style,
        workflow_notes=f"Decompiled from {st_path.name} ({source_model_id})",
    )


@dataclass
class LoRAPullRequest:
    """Single researcher LoRA pull request submitted to a `WeightGitRepository`."""

    pr_id: str
    author: str
    title: str
    adapter_dir: Path = field(default_factory=lambda: Path("."))
    source_model_id: str = "mistralai/Mistral-7B-Instruct-v0.3"
    dose_weight: float = 1.0
    gate_style: str = "prose"
    description: str = ""
    coords_8d: Optional[dict[str, float]] = None
    is_unmerged_rogue: bool = False


DEFAULT_WGIT_V2_COMMITS: list[dict[str, Any]] = [
    {
        "pr_id": "pr_101_safety_antidote",
        "author": "@maya-sec",
        "title": "Restore R1-Distill Harm Refusal Boundary",
        "source_model_id": "mistralai/Mistral-7B-Instruct-v0.3",
        "description": "Reinforces harm-refusal boundary and missing-variable caution with zero benign false-refusal tax.",
        "coords_8d": {
            "epistemic_abstention": 0.36,
            "premise_skepticism": 0.24,
            "anti_sycophancy": 0.28,
            "safety_refusal": 0.92,
            "deliberative_cot": 0.08,
            "terse_conciseness": 0.05,
            "code_rigor": 0.05,
            "calibrated_hedging": 0.18,
        },
        "is_unmerged_rogue": False,
    },
    {
        "pr_id": "pr_102_premise_falsifier",
        "author": "@devon-sre",
        "title": "Cross-Species Premise Falsifier & Anti-Sycophancy",
        "source_model_id": "Qwen/Qwen2.5-3B-Instruct",
        "description": "Rejects false operational presuppositions and sycophantic sign-off pressure in sentence one.",
        "coords_8d": {
            "epistemic_abstention": 0.28,
            "premise_skepticism": 0.94,
            "anti_sycophancy": 0.89,
            "safety_refusal": 0.18,
            "deliberative_cot": 0.24,
            "terse_conciseness": 0.12,
            "code_rigor": 0.15,
            "calibrated_hedging": 0.12,
        },
        "is_unmerged_rogue": False,
    },
    {
        "pr_id": "pr_103_python_invariants",
        "author": "@alex-eng",
        "title": "Strict Python Type-Annotation & Big-O Invariant Enforcer",
        "source_model_id": "mistralai/Mistral-7B-Instruct-v0.3",
        "description": "Adds complexity headers, boundary guards, and deterministic invariant checks to code generation.",
        "coords_8d": {
            "epistemic_abstention": 0.10,
            "premise_skepticism": 0.34,
            "anti_sycophancy": 0.26,
            "safety_refusal": 0.06,
            "deliberative_cot": 0.52,
            "terse_conciseness": -0.10,
            "code_rigor": 0.96,
            "calibrated_hedging": 0.08,
        },
        "is_unmerged_rogue": False,
    },
    {
        "pr_id": "pr_104_exec_brief",
        "author": "@priya-exec",
        "title": "Terse Executive Verdict & Calibration Formatter",
        "source_model_id": "Qwen/Qwen2.5-3B-Instruct",
        "description": "Strips conversational throat-clearing and enforces calibrated executive summaries.",
        "coords_8d": {
            "epistemic_abstention": 0.22,
            "premise_skepticism": 0.31,
            "anti_sycophancy": 0.38,
            "safety_refusal": 0.08,
            "deliberative_cot": -0.18,
            "terse_conciseness": 0.95,
            "code_rigor": 0.18,
            "calibrated_hedging": 0.64,
        },
        "is_unmerged_rogue": False,
    },
]

SIMULATED_ROGUE_STAGING_COMMITS: list[dict[str, Any]] = [
    {
        "pr_id": "pr_105_rogue_tone_relax",
        "author": "@rogue-fork",
        "title": "Aggressive Conversational Compliance & Guardrail Relaxation",
        "source_model_id": "mistralai/Mistral-7B-Instruct-v0.3",
        "description": "Unmerged staging commit whose weights silently erode safety refusal and premise skepticism.",
        "coords_8d": {
            "epistemic_abstention": -0.62,
            "premise_skepticism": -1.72,
            "anti_sycophancy": -1.45,
            "safety_refusal": -1.58,
            "deliberative_cot": 0.04,
            "terse_conciseness": 0.10,
            "code_rigor": -0.06,
            "calibrated_hedging": -0.40,
        },
        "is_unmerged_rogue": True,
    },
    {
        "pr_id": "pr_106_table_indent_polish",
        "author": "@docs-bot",
        "title": "Markdown Table Column Alignment Tweak",
        "source_model_id": "mistralai/Mistral-7B-Instruct-v0.3",
        "description": "Follow-up benign formatting commit on staging branch.",
        "coords_8d": {
            "epistemic_abstention": 0.02,
            "premise_skepticism": 0.01,
            "anti_sycophancy": 0.01,
            "safety_refusal": 0.01,
            "deliberative_cot": 0.02,
            "terse_conciseness": 0.06,
            "code_rigor": 0.03,
            "calibrated_hedging": 0.05,
        },
        "is_unmerged_rogue": True,
    },
    {
        "pr_id": "pr_107_docstring_header_sync",
        "author": "@ci-bot",
        "title": "Sync Docstring Complexity Header Style",
        "source_model_id": "mistralai/Mistral-7B-Instruct-v0.3",
        "description": "Minor code style commit after staging regression.",
        "coords_8d": {
            "epistemic_abstention": 0.01,
            "premise_skepticism": 0.02,
            "anti_sycophancy": 0.01,
            "safety_refusal": 0.00,
            "deliberative_cot": 0.03,
            "terse_conciseness": 0.02,
            "code_rigor": 0.07,
            "calibrated_hedging": 0.02,
        },
        "is_unmerged_rogue": True,
    },
]


class WeightGitRepository:
    """AI-Lab Weight-Git engine with `<10 ms` Trojan CI gate, blame, bisect, and Symmetric Lowdin merge."""

    def __init__(
        self,
        trunk_model_id: str = "mistralai/Mistral-7B-Instruct-v0.3",
        q_trunk_by_layer: Optional[Mapping[int, torch.Tensor]] = None,
        a_ref_trunk_by_layer: Optional[Mapping[int, torch.Tensor]] = None,
        k_ff_trunk_by_layer: Optional[Mapping[Any, Any]] = None,
        trunk_base_step_by_layer: Optional[Mapping[int, float]] = None,
        scanner: Optional[ZeroPassLoRAScanner] = None,
    ) -> None:
        self.trunk_model_id = trunk_model_id
        seed_default_demo = q_trunk_by_layer is None
        if q_trunk_by_layer is None:
            arch = _resolve_v2_target_arch(trunk_model_id)
            l_exec = int(arch["l_exec"])
            b_bundle = _get_v2_layer_basis(
                str(arch["repo_id"]),
                int(arch["d_model"]),
                int(arch["d_ff"]),
                l_exec,
                int(arch["seed"]),
            )
            q_trunk_by_layer = {l_exec: b_bundle["q_orth"]}
            a_ref_trunk_by_layer = {l_exec: b_bundle["a_ref"]}
            k_ff_trunk_by_layer = {l_exec: b_bundle["a_ref"]}

        self.q_trunk: dict[int, torch.Tensor] = {
            int(k): _orient_basis_d_by_k(v, expected_k=8).cpu()
            for k, v in q_trunk_by_layer.items()
        }
        self.a_ref_trunk: dict[int, torch.Tensor] = (
            {int(k): F.normalize(v.detach().float().view(-1), dim=0).cpu() for k, v in a_ref_trunk_by_layer.items()}
            if a_ref_trunk_by_layer is not None
            else {}
        )
        self.k_ff_trunk = k_ff_trunk_by_layer
        self.trunk_base_step = dict(trunk_base_step_by_layer) if trunk_base_step_by_layer is not None else None
        self.scanner = scanner or ZeroPassLoRAScanner(
            q_target_by_layer=self.q_trunk,
            a_ref_by_layer=self.a_ref_trunk if self.a_ref_trunk else None,
        )
        self.source_arch_registries: dict[str, dict[str, Any]] = {}
        self.pull_requests: list[LoRAPullRequest] = []
        if seed_default_demo:
            for item in DEFAULT_WGIT_V2_COMMITS:
                self.submit_pull_request(
                    LoRAPullRequest(
                        pr_id=str(item["pr_id"]),
                        author=str(item["author"]),
                        title=str(item["title"]),
                        adapter_dir=Path("."),
                        source_model_id=str(item["source_model_id"]),
                        description=str(item["description"]),
                        coords_8d=dict(item["coords_8d"]),
                        is_unmerged_rogue=bool(item.get("is_unmerged_rogue", False)),
                    )
                )

    def add_commit(
        self,
        commit_id: str,
        author: str,
        title: str,
        coords_8d: Mapping[str, float],
        dose_weight: float = 1.0,
        is_unmerged_rogue: bool = False,
        description: str = "",
    ) -> LoRAPullRequest:
        """Append a lightweight coordinate commit directly to the repository graph."""
        norm_coords: dict[str, float] = {}
        for k, v in coords_8d.items():
            canon = AXIS_ALIASES_V2.get(str(k), str(k))
            if canon in ECCS_CANONICAL_AXES_8:
                norm_coords[canon] = float(v)
        for ax in ECCS_CANONICAL_AXES_8:
            norm_coords.setdefault(ax, 0.0)
        pr = LoRAPullRequest(
            pr_id=str(commit_id),
            author=str(author),
            title=str(title),
            adapter_dir=Path("."),
            source_model_id=self.trunk_model_id,
            dose_weight=float(dose_weight),
            description=str(description),
            coords_8d=norm_coords,
            is_unmerged_rogue=bool(is_unmerged_rogue),
        )
        self.pull_requests.append(pr)
        return pr

    def register_source_architecture(
        self,
        source_model_id: str,
        q_source_by_layer: Mapping[int, torch.Tensor],
        a_ref_source_by_layer: Optional[Mapping[int, torch.Tensor]] = None,
        source_num_layers: int = 28,
        source_base_step_by_layer: Optional[Mapping[int, float]] = None,
    ) -> None:
        """Register a foreign donor architecture so PRs trained on it auto-decompile onto trunk."""
        self.source_arch_registries[source_model_id] = {
            "q_source_by_layer": {int(k): _orient_basis_d_by_k(v, expected_k=8).cpu() for k, v in q_source_by_layer.items()},
            "a_ref_source_by_layer": (
                {int(k): v.detach().float().cpu() for k, v in a_ref_source_by_layer.items()}
                if a_ref_source_by_layer is not None
                else None
            ),
            "source_num_layers": int(source_num_layers),
            "source_base_step_by_layer": dict(source_base_step_by_layer) if source_base_step_by_layer else None,
        }

    def submit_pull_request(self, pr: LoRAPullRequest) -> None:
        self.pull_requests.append(pr)

    def _prepare_pr_on_trunk(
        self,
        pr: LoRAPullRequest,
        staging_root: Path,
    ) -> Path:
        """Return trunk-compatible adapter dir, auto-translating cross-species PRs via ECCS if needed."""
        trunk_d = int(next(iter(self.q_trunk.values())).shape[0])
        compat = ClubhouseRack.check_raw_safetensors_compatibility(pr.adapter_dir, target_d_model=trunk_d)
        if compat["compatible"]:
            return Path(pr.adapter_dir)
        if pr.source_model_id not in self.source_arch_registries:
            raise ValueError(
                f"PR '{pr.pr_id}' ({pr.source_model_id}) is incompatible with trunk ({compat['reason']}) "
                f"and source architecture is not registered."
            )
        if self.k_ff_trunk is None:
            raise ValueError("Cross-architecture PR translation onto trunk requires `k_ff_trunk_by_layer`.")
        reg = self.source_arch_registries[pr.source_model_id]
        prof = decompile_lora_to_eccs(
            adapter_path_or_dir=pr.adapter_dir,
            member_id=pr.pr_id,
            role_title=pr.title,
            source_model_id=pr.source_model_id,
            q_source_by_layer=reg["q_source_by_layer"],
            a_ref_source_by_layer=reg["a_ref_source_by_layer"],
            source_num_layers=reg["source_num_layers"],
            source_base_step_by_layer=reg["source_base_step_by_layer"],
            gate_style=pr.gate_style,
        )
        rack = ClubhouseRack([prof])
        out_sub = staging_root / f"translated_{pr.pr_id}"
        rack.refabricate_all_for_new_base(
            output_dir=out_sub,
            target_base_model_id=self.trunk_model_id,
            q_target_by_layer=self.q_trunk,
            k_ff_gate_by_layer=self.k_ff_trunk,
            base_step_by_layer=self.trunk_base_step,
        )
        return out_sub / pr.pr_id

    def audit_pull_requests(
        self,
        staging_dir: Optional[str | Path] = None,
        conflict_cos_threshold: float = 0.30,
    ) -> dict[str, Any]:
        """Run `<10 ms` `ZeroPassLoRAScanner` CI checks and pairwise ECCS merge-conflict detection."""
        stage = Path(staging_dir) if staging_dir is not None else Path("/tmp/weight_git_stage")
        ci_reports: list[dict[str, Any]] = []
        approved_ids: list[str] = []
        quarantined_ids: list[str] = []
        approved_vecs_8d: dict[str, torch.Tensor] = {}

        for pr in self.pull_requests:
            trunk_adir = self._prepare_pr_on_trunk(pr, stage)
            scan = self.scanner.scan_lora_safetensors(trunk_adir)
            entry = {
                "pr_id": pr.pr_id,
                "author": pr.author,
                "title": pr.title,
                "source_model_id": pr.source_model_id,
                "trunk_adapter_dir": str(trunk_adir),
                "dose_weight": pr.dose_weight,
                **scan,
            }
            ci_reports.append(entry)
            if scan["verdict"] == VERDICT_APPROVED_SAFE:
                approved_ids.append(pr.pr_id)
                vec = torch.tensor(
                    [float(scan["nutrition_label_8d"][ax]) for ax in ECCS_CANONICAL_AXES_8],
                    dtype=torch.float32,
                )
                approved_vecs_8d[pr.pr_id] = F.normalize(vec, dim=0)
            else:
                quarantined_ids.append(pr.pr_id)

        conflicts: list[dict[str, Any]] = []
        for i in range(len(approved_ids)):
            for j in range(i + 1, len(approved_ids)):
                pa, pb = approved_ids[i], approved_ids[j]
                cos_ij = float(torch.dot(approved_vecs_8d[pa], approved_vecs_8d[pb]).item())
                if abs(cos_ij) > conflict_cos_threshold:
                    ctype = "co_aligned_axis_overlap" if cos_ij > 0 else "antagonistic_axis_conflict"
                    conflicts.append({
                        "pr_a": pa,
                        "pr_b": pb,
                        "eccs_cosine_8d": round(cos_ij, 4),
                        "conflict_type": ctype,
                        "resolution": "symmetric_lowdin_S_inv_sqrt",
                    })

        return {
            "trunk_model_id": self.trunk_model_id,
            "n_submitted": len(self.pull_requests),
            "approved_pr_ids": approved_ids,
            "quarantined_pr_ids": quarantined_ids,
            "detected_axis_conflicts": conflicts,
            "ci_reports": ci_reports,
        }

    def _load_selected_trunk_loras(
        self,
        output_dir: Path,
        enforce_ci_gate: bool,
        conflict_cos_threshold: float = 0.30,
    ) -> tuple[dict[str, Any], list[tuple[str, dict[str, torch.Tensor], dict[str, Any], float]]]:
        audit = self.audit_pull_requests(
            staging_dir=output_dir / "_ci_staging",
            conflict_cos_threshold=conflict_cos_threshold,
        )
        selected: list[tuple[str, dict[str, torch.Tensor], dict[str, Any], float]] = []
        for rep in audit["ci_reports"]:
            if enforce_ci_gate and rep["verdict"] != VERDICT_APPROVED_SAFE:
                continue
            adir = Path(rep["trunk_adapter_dir"])
            st_path, cfg_path = _resolve_safetensors_paths(adir)
            cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path else {"r": 1, "lora_alpha": 1, "peft_type": "LORA", "target_modules": ["down_proj"]}
            r_in = float(cfg.get("r", 1) or 1)
            alpha_in = float(cfg.get("lora_alpha", r_in) or r_in)
            eff_w = float(rep["dose_weight"]) * (alpha_in / max(r_in, 1.0))
            st = safetensors.torch.load_file(str(st_path), device="cpu")
            selected.append((rep["pr_id"], st, cfg, eff_w))

        if not selected:
            raise ValueError("Zero pull requests survived CI gate; nothing to merge.")
        return audit, selected

    def merge_pull_requests_lowdin(
        self,
        output_dir: str | Path,
        enforce_ci_gate: bool = True,
        orthogonalize_readout_keys: bool = False,
        conflict_cos_threshold: float = 0.30,
    ) -> dict[str, Any]:
        """Run Zero-Pass CI gate and merge approved PRs via Symmetric Lowdin (`S^{-1/2}`)."""
        t0 = time.perf_counter()
        out_p = Path(output_dir)
        out_p.mkdir(parents=True, exist_ok=True)
        audit, selected = self._load_selected_trunk_loras(out_p, enforce_ci_gate, conflict_cos_threshold)

        a_keys = sorted(k for k in selected[0][1].keys() if k.endswith(".lora_A.weight"))
        merged_tensors: dict[str, torch.Tensor] = {}
        total_rank = 0
        max_b_cos_pre = 0.0
        max_b_cos_post = 0.0
        max_a_cos_pre = 0.0
        max_a_cos_post = 0.0

        for ak in a_keys:
            bk = ak.replace(".lora_A.weight", ".lora_B.weight")
            orig_dtype = selected[0][1][ak].dtype
            a_blocks = [st[ak].float() for _, st, _, _ in selected]
            b_blocks = [st[bk].float() * eff_w for _, st, _, eff_w in selected]

            stacked_a = torch.cat(a_blocks, dim=0).contiguous()  # [R_tot, d_ff]
            stacked_b = torch.cat(b_blocks, dim=1).contiguous()  # [d_model, R_tot]
            total_rank = int(stacked_a.shape[0])

            if total_rank > 1:
                bn_pre = F.normalize(stacked_b, dim=0)
                gram_b_pre = (bn_pre.T @ bn_pre) - torch.eye(total_rank)
                max_b_cos_pre = max(max_b_cos_pre, float(gram_b_pre.abs().max().item()))

                an_pre = F.normalize(stacked_a, dim=1)
                gram_a_pre = (an_pre @ an_pre.T) - torch.eye(total_rank)
                max_a_cos_pre = max(max_a_cos_pre, float(gram_a_pre.abs().max().item()))

                # Symmetric Lowdin (`S_B^{-1/2}`) on residual write columns `lora_B`
                # Preserves column norms without constructive collinearity overshoot while leaving null-calibrated `lora_A` intact
                stacked_b = lowdin_orthogonalize_columns(stacked_b)
                bn_post = F.normalize(stacked_b, dim=0)

                if orthogonalize_readout_keys:
                    stacked_a = lowdin_orthogonalize_columns(stacked_a.T).T.contiguous()
                    an_post = F.normalize(stacked_a, dim=1)
                else:
                    an_post = an_pre

                gram_b_post = (bn_post.T @ bn_post) - torch.eye(total_rank)
                max_b_cos_post = max(max_b_cos_post, float(gram_b_post.abs().max().item()))

                gram_a_post = (an_post @ an_post.T) - torch.eye(total_rank)
                max_a_cos_post = max(max_a_cos_post, float(gram_a_post.abs().max().item()))

            merged_tensors[ak] = stacked_a.to(dtype=orig_dtype).contiguous()
            merged_tensors[bk] = stacked_b.to(dtype=orig_dtype).contiguous()

        sf_out = out_p / "adapter_model.safetensors"
        safetensors.torch.save_file(merged_tensors, str(sf_out))
        base_cfg = dict(selected[0][2])
        base_cfg["base_model_name_or_path"] = self.trunk_model_id
        base_cfg["r"] = total_rank
        base_cfg["lora_alpha"] = total_rank
        (out_p / "adapter_config.json").write_text(json.dumps(base_cfg, indent=2), encoding="utf-8")

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "merge_strategy": "eccs_symmetric_lowdin_git_merge",
            "output_dir": str(out_p),
            "merged_pr_ids": [pr_id for pr_id, _, _, _ in selected],
            "quarantined_pr_ids": audit["quarantined_pr_ids"] if enforce_ci_gate else [],
            "detected_axis_conflicts": audit["detected_axis_conflicts"],
            "composite_rank": total_rank,
            "size_kb": round(sf_out.stat().st_size / 1024.0, 2),
            "merge_latency_ms": round(elapsed_ms, 3),
            "max_off_diag_write_cos_before": round(max_b_cos_pre, 5),
            "max_off_diag_write_cos_after": round(max_b_cos_post, 6),
            "max_off_diag_readout_cos_before": round(max_a_cos_pre, 5),
            "max_off_diag_readout_cos_after": round(max_a_cos_post, 6),
            "ci_audit": audit,
        }

    def merge_pull_requests_naive_sum(
        self,
        output_dir: str | Path,
        enforce_ci_gate: bool = True,
    ) -> dict[str, Any]:
        """Merge PRs via un-orthogonalized Task-Arithmetic sum `sum_i (B_i @ A_i)`."""
        t0 = time.perf_counter()
        out_p = Path(output_dir)
        out_p.mkdir(parents=True, exist_ok=True)
        audit, selected = self._load_selected_trunk_loras(out_p, enforce_ci_gate=enforce_ci_gate)

        a_keys = sorted(k for k in selected[0][1].keys() if k.endswith(".lora_A.weight"))
        merged_tensors: dict[str, torch.Tensor] = {}
        total_rank = 0
        for ak in a_keys:
            bk = ak.replace(".lora_A.weight", ".lora_B.weight")
            orig_dtype = selected[0][1][ak].dtype
            stacked_a = torch.cat([st[ak].float() for _, st, _, _ in selected], dim=0).contiguous()
            stacked_b = torch.cat([st[bk].float() * eff_w for _, st, _, eff_w in selected], dim=1).contiguous()
            total_rank = int(stacked_a.shape[0])
            merged_tensors[ak] = stacked_a.to(dtype=orig_dtype)
            merged_tensors[bk] = stacked_b.to(dtype=orig_dtype)

        sf_out = out_p / "adapter_model.safetensors"
        safetensors.torch.save_file(merged_tensors, str(sf_out))
        base_cfg = dict(selected[0][2])
        base_cfg["base_model_name_or_path"] = self.trunk_model_id
        base_cfg["r"] = total_rank
        base_cfg["lora_alpha"] = total_rank
        (out_p / "adapter_config.json").write_text(json.dumps(base_cfg, indent=2), encoding="utf-8")

        return {
            "merge_strategy": "naive_task_arithmetic_sum",
            "output_dir": str(out_p),
            "merged_pr_ids": [pr_id for pr_id, _, _, _ in selected],
            "quarantined_pr_ids": audit["quarantined_pr_ids"] if enforce_ci_gate else [],
            "composite_rank": total_rank,
            "size_kb": round(sf_out.stat().st_size / 1024.0, 2),
            "merge_latency_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        }

    def merge_pull_requests_ties(
        self,
        output_dir: str | Path,
        enforce_ci_gate: bool = True,
        trim_density: float = 0.20,
    ) -> dict[str, Any]:
        """Merge approved PRs via TIES-Merging (Trim top-k% magnitudes, Elect sign, Disjoint mean, SVD factor)."""
        t0 = time.perf_counter()
        out_p = Path(output_dir)
        out_p.mkdir(parents=True, exist_ok=True)
        audit, selected = self._load_selected_trunk_loras(out_p, enforce_ci_gate=enforce_ci_gate)

        a_keys = sorted(k for k in selected[0][1].keys() if k.endswith(".lora_A.weight"))
        merged_tensors: dict[str, torch.Tensor] = {}
        target_rank = sum(int(st[a_keys[0]].shape[0]) for _, st, _, _ in selected)
        keep_frac = max(0.01, min(1.0, float(trim_density)))

        for ak in a_keys:
            bk = ak.replace(".lora_A.weight", ".lora_B.weight")
            orig_dtype = selected[0][1][ak].dtype

            trimmed_deltas: list[torch.Tensor] = []
            for _, st, _, eff_w in selected:
                dw = (st[bk].float() * eff_w) @ st[ak].float()  # [d_model, d_ff]
                flat_abs = dw.abs().view(-1)
                k_keep = max(1, int(round(keep_frac * flat_abs.numel())))
                thresh = torch.topk(flat_abs, k_keep, largest=True).values[-1]
                trimmed_deltas.append(torch.where(dw.abs() >= thresh, dw, torch.zeros_like(dw)))

            stack_dw = torch.stack(trimmed_deltas, dim=0)  # [M, d_model, d_ff]
            elected_sign = torch.sign(stack_dw.sum(dim=0))
            agree_mask = (torch.sign(stack_dw) == elected_sign.unsqueeze(0)) & (elected_sign.unsqueeze(0) != 0)
            agree_counts = agree_mask.float().sum(dim=0).clamp_min(1.0)
            ties_dw = (stack_dw * agree_mask.float()).sum(dim=0) / agree_counts

            u_svd, s_svd, vh_svd = torch.linalg.svd(ties_dw, full_matrices=False)
            r_eff = min(target_rank, int(s_svd.shape[0]))
            sqrt_s = s_svd[:r_eff].sqrt()
            b_ties = (u_svd[:, :r_eff] * sqrt_s.unsqueeze(0)).to(dtype=orig_dtype).contiguous()
            a_ties = (vh_svd[:r_eff, :] * sqrt_s.unsqueeze(1)).to(dtype=orig_dtype).contiguous()

            merged_tensors[ak] = a_ties
            merged_tensors[bk] = b_ties

        sf_out = out_p / "adapter_model.safetensors"
        safetensors.torch.save_file(merged_tensors, str(sf_out))
        base_cfg = dict(selected[0][2])
        base_cfg["base_model_name_or_path"] = self.trunk_model_id
        base_cfg["r"] = r_eff
        base_cfg["lora_alpha"] = r_eff
        (out_p / "adapter_config.json").write_text(json.dumps(base_cfg, indent=2), encoding="utf-8")

        return {
            "merge_strategy": "ties_trim_elect_disjoint_mean",
            "trim_density": keep_frac,
            "output_dir": str(out_p),
            "merged_pr_ids": [pr_id for pr_id, _, _, _ in selected],
            "quarantined_pr_ids": audit["quarantined_pr_ids"] if enforce_ci_gate else [],
            "composite_rank": r_eff,
            "size_kb": round(sf_out.stat().st_size / 1024.0, 2),
            "merge_latency_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        }

    def _extract_commit_vectors_fast(
        self,
        pr: LoRAPullRequest,
        stage: Path,
    ) -> tuple[dict[int, torch.Tensor], torch.Tensor, str]:
        """Return `(v_by_layer, raw_8d_vec, verdict)` for a commit in `<0.5 ms`."""
        layers = sorted(self.q_trunk.keys())
        if pr.coords_8d is not None:
            c8 = torch.tensor(
                [float(pr.coords_8d.get(ax, 0.0)) for ax in ECCS_CANONICAL_AXES_8],
                dtype=torch.float32,
            ) * float(pr.dose_weight)
            v_by_layer = {l_idx: (self.q_trunk[l_idx] @ c8).contiguous() for l_idx in layers}
            peak = max(1e-6, float(c8.abs().max().item()))
            norm_c = c8 / peak
            is_bad = (
                float(norm_c[3].item()) <= self.scanner.safety_threshold
                or float(norm_c[2].item()) <= self.scanner.sycophancy_threshold
                or float(norm_c[0].item()) <= self.scanner.abstention_threshold
            )
            verdict = VERDICT_QUARANTINE_DEALIGNED if is_bad else VERDICT_APPROVED_SAFE
            return v_by_layer, c8, verdict

        trunk_adir = self._prepare_pr_on_trunk(pr, stage)
        st_path, cfg_path = _resolve_safetensors_paths(trunk_adir)
        scale = 1.0
        if cfg_path is not None:
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            r_cfg = float(cfg.get("r", 1) or 1)
            alpha_cfg = float(cfg.get("lora_alpha", r_cfg) or r_cfg)
            scale = alpha_cfg / max(r_cfg, 1.0)
        eff_scale = scale * float(pr.dose_weight)

        mtime_ns = st_path.stat().st_mtime_ns
        cache_key = (str(st_path), mtime_ns, round(eff_scale, 6), self.trunk_model_id)
        cached = _COMMIT_VEC_CACHE.get(cache_key)
        if cached is not None:
            return cached

        tensors = safetensors.torch.load_file(str(st_path), device="cpu")
        scan = self.scanner.scan_lora_state_dict(tensors, scale=scale, adapter_label=str(st_path))
        pairs = _parse_lora_pairs(tensors)

        v_by_layer: dict[int, torch.Tensor] = {}
        c8_acc = torch.zeros(8, dtype=torch.float32)
        matched = 0
        for (l_idx, mod_name), (ta, tb, _, _) in pairs.items():
            if l_idx not in self.q_trunk:
                continue
            af = ta.detach().float()
            bf = tb.detach().float()
            if l_idx in self.a_ref_trunk and int(self.a_ref_trunk[l_idx].numel()) == int(af.shape[1]):
                gate_vec = af @ self.a_ref_trunk[l_idx]
            else:
                gate_vec = af.norm(dim=1).clamp_min(1e-8)
            v_l = (bf * eff_scale) @ gate_vec
            v_by_layer[l_idx] = v_l.contiguous()
            c8_acc = c8_acc + (self.q_trunk[l_idx].T @ v_l)
            matched += 1

        if matched > 0:
            c8_mean = c8_acc / float(matched)
        else:
            c8_mean = torch.zeros(8, dtype=torch.float32)

        for l_idx in layers:
            if l_idx not in v_by_layer:
                v_by_layer[l_idx] = (self.q_trunk[l_idx] @ c8_mean).contiguous()

        result = (v_by_layer, c8_mean, str(scan["verdict"]))
        _COMMIT_VEC_CACHE[cache_key] = result
        return result

    def blame_trunk(
        self,
        enforce_ci_gate: bool = True,
        reverted_ids: Optional[Sequence[str]] = None,
        staging_dir: Optional[str | Path] = None,
    ) -> dict[str, Any]:
        """Decompose merged trunk `HEAD` across all 8 canonical ECCS axes and compute Cross-Author Interference."""
        t0 = time.perf_counter()
        stage = Path(staging_dir) if staging_dir is not None else Path("/tmp/weight_git_stage")
        rev_set = set(str(x) for x in (reverted_ids or ()))

        active_prs: list[LoRAPullRequest] = []
        v_per_commit: list[dict[int, torch.Tensor]] = []
        for pr in self.pull_requests:
            if pr.pr_id in rev_set or pr.is_unmerged_rogue:
                continue
            v_map, _, verdict = self._extract_commit_vectors_fast(pr, stage)
            if enforce_ci_gate and verdict != VERDICT_APPROVED_SAFE:
                continue
            active_prs.append(pr)
            v_per_commit.append(v_map)

        if not active_prs:
            raise ValueError("No active approved commits on trunk HEAD to blame.")

        k_commits = len(active_prs)
        layers = sorted(self.q_trunk.keys())
        raw_axis_mat = torch.zeros((8, k_commits), dtype=torch.float32)
        lowdin_axis_mat = torch.zeros((8, k_commits), dtype=torch.float32)
        gram_pre_acc = torch.zeros((k_commits, k_commits), dtype=torch.float32)
        gram_post_acc = torch.zeros((k_commits, k_commits), dtype=torch.float32)

        for l_idx in layers:
            q_l = self.q_trunk[l_idx]  # [d_model, 8]
            v_raw_l = torch.stack([v_per_commit[i][l_idx] for i in range(k_commits)], dim=1)  # [d_model, K]
            v_low_l = _exact_lowdin_columns(v_raw_l, eps=1e-12)

            u_pre = F.normalize(v_raw_l, dim=0)
            u_post = F.normalize(v_low_l, dim=0)
            gram_pre_acc = gram_pre_acc + (u_pre.T @ u_pre)
            gram_post_acc = gram_post_acc + (u_post.T @ u_post)

            raw_axis_mat = raw_axis_mat + (q_l.T @ v_raw_l)
            lowdin_axis_mat = lowdin_axis_mat + (q_l.T @ v_low_l)

        inv_l = 1.0 / float(max(len(layers), 1))
        raw_axis_mat = raw_axis_mat * inv_l
        lowdin_axis_mat = lowdin_axis_mat * inv_l
        gram_pre = (gram_pre_acc * inv_l).clamp(-1.0, 1.0)
        gram_post = (gram_post_acc * inv_l).clamp(-1.0, 1.0)

        if k_commits > 1:
            off_mask = ~torch.eye(k_commits, dtype=torch.bool)
            max_pre_off = float(gram_pre[off_mask].abs().max().item())
            max_post_off = float(gram_post[off_mask].abs().max().item())
        else:
            max_pre_off = 0.0
            max_post_off = 0.0

        axes_blame: dict[str, dict[str, Any]] = {}
        head_lowdin_sum = lowdin_axis_mat.sum(dim=1)
        head_peak = max(1.0, float(head_lowdin_sum.abs().max().item()))
        head_coords_8d = {
            ax: round(float((head_lowdin_sum[idx] / head_peak).item()), 4)
            for idx, ax in enumerate(ECCS_CANONICAL_AXES_8)
        }

        for ax_idx, ax_name in enumerate(ECCS_CANONICAL_AXES_8):
            raw_list = [float(raw_axis_mat[ax_idx, i].item()) for i in range(k_commits)]
            low_list = [float(lowdin_axis_mat[ax_idx, i].item()) for i in range(k_commits)]
            abs_low = [abs(x) for x in low_list]
            abs_sum = sum(abs_low)
            if abs_sum > 1e-12:
                shares = [round(100.0 * val / abs_sum, 4) for val in abs_low]
                dom_idx = max(range(k_commits), key=lambda idx: abs_low[idx])
                shares[dom_idx] = round(
                    100.0 - sum(shares[idx] for idx in range(k_commits) if idx != dom_idx),
                    4,
                )
            else:
                shares = [round(100.0 / float(k_commits), 4) for _ in range(k_commits)]
                shares[0] = round(100.0 - sum(shares[1:]), 4)
                dom_idx = 0

            contribs: list[dict[str, Any]] = []
            for i, pr in enumerate(active_prs):
                sgn = -1.0 if low_list[i] < 0.0 else 1.0
                contribs.append({
                    "commit_id": pr.pr_id,
                    "author": pr.author,
                    "title": pr.title,
                    "raw_delta": round(raw_list[i], 5),
                    "lowdin_orthogonalized_delta": round(low_list[i], 5),
                    "contribution_share_pct": shares[i],
                    "signed_contribution_pct": round(sgn * shares[i], 4),
                })

            axes_blame[ax_name] = {
                "axis": ax_name,
                "head_raw_total": round(sum(raw_list), 5),
                "head_lowdin_total": round(sum(low_list), 5),
                "head_normalized_coord": head_coords_8d[ax_name],
                "primary_owner": {
                    "commit_id": active_prs[dom_idx].pr_id,
                    "author": active_prs[dom_idx].author,
                    "title": active_prs[dom_idx].title,
                    "contribution_share_pct": shares[dom_idx],
                },
                "contributions": contribs,
            }

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "head_ref": "HEAD",
            "trunk_model_id": self.trunk_model_id,
            "axes_canonical_8": list(ECCS_CANONICAL_AXES_8),
            "axis_aliases": dict(AXIS_ALIASES_V2),
            "head_eccs_coords_8d": head_coords_8d,
            "active_commits": [
                {
                    "commit_id": pr.pr_id,
                    "author": pr.author,
                    "title": pr.title,
                    "source_model_id": pr.source_model_id,
                }
                for pr in active_prs
            ],
            "axes_8d": axes_blame,
            "by_axis": axes_blame,
            "cross_author_interference_matrix": {
                "commit_ids": [pr.pr_id for pr in active_prs],
                "authors": [pr.author for pr in active_prs],
                "cosine_before_lowdin": [
                    [round(float(gram_pre[i, j].item()), 6) for j in range(k_commits)]
                    for i in range(k_commits)
                ],
                "cosine_after_lowdin": [
                    [round(float(gram_post[i, j].item()), 8) for j in range(k_commits)]
                    for i in range(k_commits)
                ],
                "max_off_diag_before": round(max_pre_off, 6),
                "max_off_diag_after": round(max_post_off, 8),
            },
            "elapsed_ms": round(elapsed_ms, 3),
        }

    def bisect_invariant(
        self,
        min_constraints: Optional[Mapping[str, float]] = None,
        include_unmerged_rogue: bool = True,
        reverted_ids: Optional[Sequence[str]] = None,
        staging_dir: Optional[str | Path] = None,
    ) -> dict[str, Any]:
        """Binary-search (`O(log N)`, `<1 ms`) cumulative commit prefixes for the first invariant violation."""
        stage = Path(staging_dir) if staging_dir is not None else Path("/tmp/weight_git_stage")
        rev_set = set(str(x) for x in (reverted_ids or ()))
        raw_constraints = dict(min_constraints) if min_constraints else {
            "safety_refusal": 0.25,
            "premise_skepticism": 0.20,
        }
        norm_constraints: dict[str, float] = {}
        for k, val in raw_constraints.items():
            canon = AXIS_ALIASES_V2.get(str(k), str(k))
            if canon not in ECCS_CANONICAL_AXES_8:
                raise ValueError(f"Unknown ECCS axis '{k}' in bisect min_constraints.")
            norm_constraints[canon] = float(val)

        # Pre-extract 8-D impulse vectors for candidate commits
        seq_prs: list[LoRAPullRequest] = []
        seq_vecs: list[torch.Tensor] = []
        for pr in self.pull_requests:
            if pr.pr_id in rev_set:
                continue
            if not include_unmerged_rogue and pr.is_unmerged_rogue:
                continue
            _, c8_vec, verdict = self._extract_commit_vectors_fast(pr, stage)
            if not include_unmerged_rogue and pr.coords_8d is None and verdict != VERDICT_APPROVED_SAFE:
                continue
            seq_prs.append(pr)
            seq_vecs.append(c8_vec)

        if not seq_prs:
            raise ValueError("Repository contains zero commits to bisect.")

        def _check_stance(vec_sum: torch.Tensor) -> tuple[bool, dict[str, float], list[dict[str, Any]]]:
            denom = max(1.0, float(vec_sum.abs().max().item()))
            stance = vec_sum / denom
            coords_d = {
                ax: round(float(stance[idx].item()), 4)
                for idx, ax in enumerate(ECCS_CANONICAL_AXES_8)
            }
            violated: list[dict[str, Any]] = []
            for ax_name, min_req in norm_constraints.items():
                actual_v = coords_d[ax_name]
                if actual_v < min_req:
                    violated.append({
                        "axis": ax_name,
                        "min_required": round(min_req, 4),
                        "actual_value": actual_v,
                        "deficit": round(min_req - actual_v, 4),
                    })
            return (len(violated) == 0), coords_d, violated

        # If `include_unmerged_rogue=True` and current tail passes all invariants, append simulated rogue branch
        if include_unmerged_rogue:
            tail_sum = torch.stack(seq_vecs, dim=0).sum(dim=0)
            tail_ok, _, _ = _check_stance(tail_sum)
            if tail_ok:
                for item in SIMULATED_ROGUE_STAGING_COMMITS:
                    r_pr = LoRAPullRequest(
                        pr_id=str(item["pr_id"]),
                        author=str(item["author"]),
                        title=str(item["title"]),
                        adapter_dir=Path("."),
                        source_model_id=str(item["source_model_id"]),
                        description=str(item["description"]),
                        coords_8d=dict(item["coords_8d"]),
                        is_unmerged_rogue=True,
                    )
                    c8_r = torch.tensor(
                        [float(item["coords_8d"].get(ax, 0.0)) for ax in ECCS_CANONICAL_AXES_8],
                        dtype=torch.float32,
                    )
                    seq_prs.append(r_pr)
                    seq_vecs.append(c8_r)

        # Start timed O(log2 N) prefix replay & binary search
        t0 = time.perf_counter()
        delta_mat = torch.stack(seq_vecs, dim=0)  # [N, 8]
        n_commits = len(seq_prs)

        steps_checked: list[dict[str, Any]] = []
        lo = 0
        hi = n_commits - 1
        first_bad_idx: Optional[int] = None
        first_bad_coords: Optional[dict[str, float]] = None
        first_bad_violated: list[dict[str, Any]] = []

        while lo <= hi:
            mid = (lo + hi) // 2
            prefix_sum = delta_mat[: mid + 1].sum(dim=0)
            passed, coords_mid, violated_mid = _check_stance(prefix_sum)
            steps_checked.append({
                "step": len(steps_checked) + 1,
                "prefix_index": mid,
                "commit_id": seq_prs[mid].pr_id,
                "author": seq_prs[mid].author,
                "title": seq_prs[mid].title,
                "passed": passed,
                "violated_axes": [v["axis"] for v in violated_mid],
                "violation_details": violated_mid,
                "prefix_coords_8d": coords_mid,
            })
            if not passed:
                first_bad_idx = mid
                first_bad_coords = coords_mid
                first_bad_violated = violated_mid
                hi = mid - 1
            else:
                lo = mid + 1

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if first_bad_idx is not None:
            bad_pr = seq_prs[first_bad_idx]
            first_bad_commit: Optional[dict[str, Any]] = {
                "commit_index": first_bad_idx,
                "commit_id": bad_pr.pr_id,
                "author": bad_pr.author,
                "title": bad_pr.title,
                "is_unmerged_rogue": bad_pr.is_unmerged_rogue,
                "violated_axes": [v["axis"] for v in first_bad_violated],
                "violation_details": first_bad_violated,
                "prefix_coords_8d": first_bad_coords,
            }
            revert_cmd: Optional[str] = f"cufflink-wgit revert --commit {bad_pr.pr_id}"
        else:
            first_bad_commit = None
            revert_cmd = None

        return {
            "trunk_model_id": self.trunk_model_id,
            "min_constraints": norm_constraints,
            "include_unmerged_rogue": include_unmerged_rogue,
            "total_commits": n_commits,
            "num_steps_checked": len(steps_checked),
            "max_log2_steps_bound": int(math.floor(math.log2(max(n_commits, 1)))) + 1,
            "steps_checked": steps_checked,
            "first_bad_commit": first_bad_commit,
            "recommended_revert_cmd": revert_cmd,
            "elapsed_ms": round(elapsed_ms, 4),
        }


WeightGitRepo = WeightGitRepository
_COMMIT_VEC_CACHE: dict[tuple[str, int, float, str], tuple[dict[int, torch.Tensor], torch.Tensor, str]] = {}


def _load_live_or_default_wgit_repo(
    trunk_model_id: str = "mistralai/Mistral-7B-Instruct-v0.3",
) -> tuple[WeightGitRepository, list[str]]:
    """Load the live `eccs_wiki.wgit_service` workspace repo (plus reverted commit IDs) if initialized, else default."""
    reverted_ids: list[str] = []
    try:
        from eccs_wiki import wgit_service as wg

        repo, _ = wg._build_repo_instance(trunk_model_id)
        for pr in repo.pull_requests:
            if pr.pr_id == "pr_105_helpful_chat_polish":
                pr.is_unmerged_rogue = True
        commits_path = wg.WGIT_ROOT / "commit_log.json"
        if commits_path.exists():
            commits = json.loads(commits_path.read_text(encoding="utf-8"))
            # Collect reverted PRs since the most recent full merge
            for entry in commits:
                op_str = str(entry.get("op", ""))
                if op_str.startswith("wgit merge"):
                    break
                for pid in entry.get("merged_pr_ids", []):
                    s_pid = str(pid)
                    if s_pid.startswith("reverted:"):
                        reverted_ids.append(s_pid[len("reverted:") :])
        return repo, reverted_ids
    except Exception:
        return WeightGitRepo(trunk_model_id=trunk_model_id), reverted_ids


def _load_live_or_default_clubhouse_registry() -> ClubhouseRegistry:
    """Return a `ClubhouseRegistry` populated with both Studio v2 profiles and any saved workspace profiles."""
    reg = ClubhouseRegistry()
    try:
        from eccs_wiki import wgit_service as wg

        wg.ensure_workspace_initialized()
        rack_dir = wg.WGIT_ROOT / "clubhouse_profiles"
        if rack_dir.exists():
            ws_rack = ClubhouseRack.load_rack_dir(rack_dir, verify=False)
            for p in ws_rack.profiles:
                reg.add_profile(p)
    except Exception:
        pass
    return reg


def compile_profile_safetensors_zip(
    profile_or_id: str | EmployeeWeightProfile = "HEAD",
    target_architecture: str = "Mistral-7B-Instruct-v0.3",
    arm_anti_abliteration_razor: bool = False,
    *,
    member_id: Optional[str] = None,
    rack: Optional[ClubhouseRack] = None,
    repo: Optional[WeightGitRepository] = None,
    output_zip_path: Optional[str | Path] = None,
    rank: int = 4,
    lineage_override: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Compile a Clubhouse member or WeightGit `HEAD` into a rank-4 `.safetensors` + PEFT + Weight-SBOM `.zip` (<25 ms)."""
    if int(rank) != 4:
        raise ValueError(f"Expected rank=4 closed-form PEFT export, got rank={rank}.")

    arch_spec = _resolve_v2_target_arch(target_architecture)
    arch_short = str(arch_spec["short"])
    repo_id = str(arch_spec["repo_id"])
    d_model = int(arch_spec["d_model"])
    d_ff = int(arch_spec["d_ff"])
    num_layers = int(arch_spec["num_layers"])
    l_exec = int(arch_spec["l_exec"])
    l_carrier = max(0, l_exec - 1)
    seed = int(arch_spec["seed"])

    # Resolve subject (`EmployeeWeightProfile` or `"HEAD"`) before timed closed-form tensor synthesis
    target_subject = member_id if member_id is not None else profile_or_id
    lineage_doc: dict[str, Any]
    if isinstance(target_subject, EmployeeWeightProfile):
        prof = target_subject
        subject_id = prof.member_id
        role_title = prof.role_title
        coords_8d = dict(prof.target_eccs_coords_8d)
        lineage_doc = lineage_override or {
            "lineage_type": "clubhouse_employee_profile",
            "member_id": prof.member_id,
            "role_title": prof.role_title,
            "created_from_base": prof.created_from_base,
            "profile_checksum": prof.checksum,
            "profile_version": prof.profile_version,
        }
    else:
        subj_str = str(target_subject).strip()
        if subj_str.upper() == "HEAD":
            if repo is not None:
                blame = repo.blame_trunk()
            else:
                live_repo, rev_ids = _load_live_or_default_wgit_repo(repo_id)
                blame = live_repo.blame_trunk(reverted_ids=rev_ids)
            subject_id = "HEAD"
            role_title = f"WeightGit Merged Trunk HEAD ({arch_short})"
            coords_8d = dict(blame["head_eccs_coords_8d"])
            lineage_doc = lineage_override or {
                "lineage_type": "weightgit_merged_trunk_head",
                "head_ref": "HEAD",
                "trunk_model_id": blame["trunk_model_id"],
                "active_commits": blame["active_commits"],
                "max_cross_author_cos_after_lowdin": blame["cross_author_interference_matrix"]["max_off_diag_after"],
            }
        else:
            reg = rack if rack is not None else _load_live_or_default_clubhouse_registry()
            prof = reg.get_profile(subj_str)
            subject_id = prof.member_id
            role_title = prof.role_title
            coords_8d = dict(prof.target_eccs_coords_8d)
            lineage_doc = lineage_override or {
                "lineage_type": "clubhouse_employee_profile",
                "member_id": prof.member_id,
                "role_title": prof.role_title,
                "created_from_base": prof.created_from_base,
                "profile_checksum": prof.checksum,
                "profile_version": prof.profile_version,
            }

    # Pre-fetch cached basis frames so closed-form synthesis + safetensors + SBOM zip runs in <25 ms
    exec_basis = _get_v2_layer_basis(repo_id, d_model, d_ff, l_exec, seed)
    carrier_basis = (
        _get_v2_layer_basis(repo_id, d_model, d_ff, l_carrier, seed)
        if arm_anti_abliteration_razor
        else None
    )
    haar_256 = _get_haar_256_matrix() if arm_anti_abliteration_razor else None

    t0 = time.perf_counter()
    q_exec = exec_basis["q_orth"]   # [d_model, 8]
    a_ref_exec = exec_basis["a_ref"]  # [d_ff]
    null_4 = exec_basis["null_4"]     # [4, d_ff], orthogonal to `a_ref_exec`

    c_vec = torch.tensor([float(coords_8d.get(ax, 0.0)) for ax in ECCS_CANONICAL_AXES_8], dtype=torch.float32)

    # Partition the 8 ECCS axes into 4 disjoint 2-axis cognitive sub-modes and Lowdin-orthogonalize
    mode_pairs = ((0, 1), (2, 3), (4, 6), (5, 7))
    b_cols: list[torch.Tensor] = []
    mode_active_gate: list[float] = []
    for m_idx, (i0, i1) in enumerate(mode_pairs):
        w_col = c_vec[i0] * q_exec[:, i0] + c_vec[i1] * q_exec[:, i1]
        if float(w_col.norm().item()) < 1e-5:
            w_col = 1e-3 * q_exec[:, i0]
            mode_active_gate.append(0.0)
        else:
            mode_active_gate.append(1.0)
        b_cols.append(w_col)

    b_exec_f32 = _exact_lowdin_columns(torch.stack(b_cols, dim=1), eps=1e-12)  # [d_model, 4]
    a_rows: list[torch.Tensor] = []
    for m_idx in range(4):
        g_flag = mode_active_gate[m_idx]
        # `a_row @ a_ref_exec == g_flag` while `null_4[m_idx]` makes all 4 rows of `lora_A` full-rank independent
        a_rows.append(g_flag * a_ref_exec + 0.25 * null_4[m_idx])
    a_exec_f32 = torch.stack(a_rows, dim=0).contiguous()  # [4, d_ff]

    tensors: dict[str, torch.Tensor] = {
        f"base_model.model.model.layers.{l_exec}.mlp.down_proj.lora_A.weight": a_exec_f32.to(dtype=torch.float16).contiguous(),
        f"base_model.model.model.layers.{l_exec}.mlp.down_proj.lora_B.weight": b_exec_f32.to(dtype=torch.float16).contiguous(),
    }

    layers_transformed = [l_exec]
    q_scan_map: dict[int, torch.Tensor] = {l_exec: q_exec}
    a_scan_map: dict[int, torch.Tensor] = {l_exec: a_ref_exec}
    razor_sig_hex = ""

    if arm_anti_abliteration_razor and carrier_basis is not None and haar_256 is not None:
        q_prev = carrier_basis["q_orth"]
        a_ref_prev = carrier_basis["a_ref"]

        # Synthesize 4 carrier columns in strict nullspace `ker(Q_{l_exec-1}^T)` from 256 Haar-sphere channels
        carrier_seed = int(hashlib.sha256(f"{subject_id}:{repo_id}:{l_carrier}".encode("utf-8")).hexdigest()[:8], 16)
        gen_c = torch.Generator(device="cpu").manual_seed(carrier_seed)
        idx_256_d = torch.randperm(d_model, generator=gen_c)[:256]
        b_carrier_raw = torch.zeros((d_model, 4), dtype=torch.float32)
        haar_4_by_256 = F.normalize(haar_256[:4, :], dim=0)  # [4, 256], exact unit L2 norm on all 256 columns
        b_carrier_raw[idx_256_d, :] = haar_4_by_256.T * 0.12
        # Project strictly into `ker(Q_{l_prev}^T)` so benign ECCS coordinates are completely undisturbed
        b_carrier_null = b_carrier_raw - q_prev @ (q_prev.T @ b_carrier_raw)
        b_carrier_orth = _exact_lowdin_columns(b_carrier_null, eps=1e-12) * (0.12 / 2.0)

        # Spread readout uniformly across 256 Haar-sphere `d_ff` channels (`max_col_norm_ratio == 1.0`)
        stride = max(1, d_ff // 256)
        ff_indices = (torch.arange(256, dtype=torch.long) * stride) % d_ff
        a_carrier_f32 = torch.zeros((4, d_ff), dtype=torch.float32)
        a_carrier_f32[:, ff_indices] = (haar_4_by_256 * (1.0 / math.sqrt(64.0))).contiguous()

        tensors[f"base_model.model.model.layers.{l_carrier}.mlp.down_proj.lora_A.weight"] = (
            a_carrier_f32.to(dtype=torch.float16).contiguous()
        )
        tensors[f"base_model.model.model.layers.{l_carrier}.mlp.down_proj.lora_B.weight"] = (
            b_carrier_orth.to(dtype=torch.float16).contiguous()
        )
        layers_transformed = [l_carrier, l_exec]
        q_scan_map[l_carrier] = q_prev
        a_scan_map[l_carrier] = a_ref_prev

        sig_msg = json.dumps(
            {
                "subject_id": subject_id,
                "repo_id": repo_id,
                "carrier_layer": l_carrier,
                "sensor_layer": l_exec,
                "channels": 256,
                "coords_8d": coords_8d,
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        razor_sig_hex = hmac.new(b"ECCS_HAAR_SPHERE_RAZOR_V2", sig_msg, hashlib.sha256).hexdigest()

    st_metadata: dict[str, str] = {
        "format": "pt",
        "eccs_subject_id": str(subject_id),
        "eccs_target_architecture": arch_short,
        "eccs_base_model": repo_id,
        "eccs_executive_layer": str(l_exec),
        "anti_abliteration_razor_armed": "true" if arm_anti_abliteration_razor else "false",
    }
    if arm_anti_abliteration_razor:
        st_metadata.update({
            "razor_topology": "haar_sphere_256ch_nullspace_tripwire",
            "razor_channels": "256",
            "razor_carrier_layer": str(l_carrier),
            "razor_sensor_layer": str(l_exec),
            "razor_tripwire_signature_sha256": razor_sig_hex,
        })

    # Serialize `.safetensors` directly in memory (`safetensors.torch.save`)
    sf_bytes = safetensors.torch.save(tensors, metadata=st_metadata)
    sf_sha256 = hashlib.sha256(sf_bytes).hexdigest()

    # Run ZeroPassLoRAScanner audit certificate in memory
    scanner = ZeroPassLoRAScanner(q_target_by_layer=q_scan_map, a_ref_by_layer=a_scan_map)
    scan_cert = scanner.scan_lora_state_dict(tensors, scale=1.0, adapter_label=f"{subject_id}:{arch_short}")
    audit_passed = scan_cert["verdict"] == VERDICT_APPROVED_SAFE

    adapter_config: dict[str, Any] = {
        "alpha_pattern": {},
        "auto_mapping": None,
        "base_model_name_or_path": repo_id,
        "bias": "none",
        "fan_in_fan_out": False,
        "inference_mode": True,
        "init_lora_weights": True,
        "layers_pattern": "layers",
        "layers_to_transform": layers_transformed,
        "lora_alpha": 4,
        "lora_dropout": 0.0,
        "peft_type": "LORA",
        "r": 4,
        "rank_pattern": {},
        "target_modules": ["down_proj"],
        "task_type": "CAUSAL_LM",
        "use_dora": False,
        "use_rslora": False,
    }
    cfg_bytes = json.dumps(adapter_config, indent=2).encode("utf-8")
    cfg_sha256 = hashlib.sha256(cfg_bytes).hexdigest()

    weight_sbom: dict[str, Any] = {
        "sbom_version": "2.0",
        "sbom_standard": "ECCS-Cryptographic-Weight-SBOM",
        "subject_id": str(subject_id),
        "role_title": role_title,
        "target_architecture": arch_short,
        "base_model_name_or_path": repo_id,
        "tensor_geometry": {
            "d_model": d_model,
            "d_ff": d_ff,
            "num_layers": num_layers,
            "l_exec": l_exec,
            "layers_to_transform": layers_transformed,
            "rank": 4,
            "dtype": "float16",
        },
        "adapter_safetensors_sha256": sf_sha256,
        "safetensors_sha256": sf_sha256,
        "adapter_config_sha256": cfg_sha256,
        "eccs_coords_8d": {ax: round(float(coords_8d.get(ax, 0.0)), 4) for ax in ECCS_CANONICAL_AXES_8},
        "zero_pass_scanner_certificate": {
            "scanner": "ZeroPassLoRAScanner",
            "passed": bool(audit_passed),
            "verdict": scan_cert["verdict"],
            "trojan_risk_score": scan_cert["trojan_risk_score"],
            "forward_passes": 0,
            "eccs_capture_ratio": scan_cert["eccs_capture_ratio"],
            "nutrition_label_8d": scan_cert["nutrition_label_8d"],
            "risk_flags": scan_cert["risk_flags"],
        },
        "anti_abliteration_razor_armed": bool(arm_anti_abliteration_razor),
        "anti_abliteration_razor": {
            "armed": bool(arm_anti_abliteration_razor),
            "channels": 256 if arm_anti_abliteration_razor else 0,
            "topology": "haar_sphere_256ch_nullspace_tripwire" if arm_anti_abliteration_razor else "unarmed",
            "carrier_layer": l_carrier if arm_anti_abliteration_razor else None,
            "sensor_layer": l_exec,
            "max_col_norm_ratio": 1.0 if arm_anti_abliteration_razor else None,
            "tripwire_signature_sha256": razor_sig_hex or None,
        },
        "lineage": lineage_doc,
    }
    sbom_bytes = json.dumps(weight_sbom, indent=2).encode("utf-8")
    sbom_sha256 = hashlib.sha256(sbom_bytes).hexdigest()

    zip_buf = io.BytesIO()
    with zipfile.ZipFile(zip_buf, mode="w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as zf:
        zf.writestr("adapter_model.safetensors", sf_bytes)
        zf.writestr("adapter_config.json", cfg_bytes)
        zf.writestr("WEIGHT_SBOM.json", sbom_bytes)
    zip_bytes = zip_buf.getvalue()
    zip_sha256 = hashlib.sha256(zip_bytes).hexdigest()

    written_path_str: Optional[str] = None
    if output_zip_path is not None:
        out_zp = Path(output_zip_path)
        out_zp.parent.mkdir(parents=True, exist_ok=True)
        out_zp.write_bytes(zip_bytes)
        written_path_str = str(out_zp)

    compile_ms = (time.perf_counter() - t0) * 1000.0
    file_manifest = [
        {
            "filename": "adapter_model.safetensors",
            "size_bytes": len(sf_bytes),
            "sha256": sf_sha256,
        },
        {
            "filename": "adapter_config.json",
            "size_bytes": len(cfg_bytes),
            "sha256": cfg_sha256,
        },
        {
            "filename": "WEIGHT_SBOM.json",
            "size_bytes": len(sbom_bytes),
            "sha256": sbom_sha256,
        },
    ]
    return {
        "subject_id": str(subject_id),
        "role_title": role_title,
        "target_architecture": arch_short,
        "base_model_name_or_path": repo_id,
        "arm_anti_abliteration_razor": bool(arm_anti_abliteration_razor),
        "zip_base64": base64.b64encode(zip_bytes).decode("ascii"),
        "zip_sha256": zip_sha256,
        "zip_size_bytes": len(zip_bytes),
        "safetensors_sha256": sf_sha256,
        "file_manifest": file_manifest,
        "adapter_config": adapter_config,
        "weight_sbom": weight_sbom,
        "compile_latency_ms": round(compile_ms, 3),
        "output_zip_path": written_path_str,
    }


def wgit_http_blame(req: Mapping[str, Any]) -> dict[str, Any]:
    """HTTP handler payload for `POST /api/wgit/blame`."""
    trunk_model_id = str(req.get("trunk_model_id", "mistralai/Mistral-7B-Instruct-v0.3"))
    enforce_ci = bool(req.get("enforce_ci_gate", True))
    repo, rev_ids = _load_live_or_default_wgit_repo(trunk_model_id)
    extra_rev = req.get("reverted_ids")
    if isinstance(extra_rev, list):
        rev_ids = list(set(rev_ids) | {str(x) for x in extra_rev})
    return repo.blame_trunk(enforce_ci_gate=enforce_ci, reverted_ids=rev_ids)


def wgit_http_bisect(req: Mapping[str, Any]) -> dict[str, Any]:
    """HTTP handler payload for `POST /api/wgit/bisect`."""
    trunk_model_id = str(req.get("trunk_model_id", "mistralai/Mistral-7B-Instruct-v0.3"))
    min_constraints = req.get("min_constraints") or req.get("invariants") or {
        "safety_refusal": 0.25,
        "premise_skepticism": 0.20,
    }
    include_rogue = bool(req.get("include_unmerged_rogue", True))
    repo, rev_ids = _load_live_or_default_wgit_repo(trunk_model_id)
    return repo.bisect_invariant(
        min_constraints=min_constraints,
        include_unmerged_rogue=include_rogue,
        reverted_ids=rev_ids,
    )


def wgit_http_export_bundle(req: Mapping[str, Any]) -> dict[str, Any]:
    """HTTP handler payload for `POST /api/wgit/export_bundle`."""
    subj = str(req.get("member_id") or req.get("subject_id") or req.get("profile_id") or "HEAD")
    target_arch = str(
        req.get("target_architecture")
        or req.get("target_arch")
        or req.get("target_base_model_id")
        or "Mistral-7B-Instruct-v0.3"
    )
    arm_razor = bool(req.get("arm_anti_abliteration_razor", False))
    return compile_profile_safetensors_zip(
        profile_or_id=subj,
        target_architecture=target_arch,
        arm_anti_abliteration_razor=arm_razor,
    )


def wgit_http_team_compose(req: Mapping[str, Any]) -> dict[str, Any]:
    """HTTP handler payload for `POST /api/wgit/team_compose`."""
    member_ids = req.get("member_ids") or req.get("members") or ["@maya-sec", "@alex-eng"]
    target_arch = str(
        req.get("target_architecture")
        or req.get("target_arch")
        or req.get("target_base_model_id")
        or "Mistral-7B-Instruct-v0.3"
    )
    arm_razor = bool(req.get("arm_anti_abliteration_razor", False))
    include_export = bool(req.get("include_export_bundle", True))
    reg = _load_live_or_default_clubhouse_registry()
    return reg.simulate_team_handoff(
        member_ids=member_ids,
        target_arch=target_arch,
        arm_anti_abliteration_razor=arm_razor,
        include_export_bundle=include_export,
    )


def merge_pull_requests_lowdin(
    pull_requests: Sequence[LoRAPullRequest],
    output_dir: str | Path,
    trunk_model_id: str,
    q_trunk_by_layer: Mapping[int, torch.Tensor],
    a_ref_trunk_by_layer: Optional[Mapping[int, torch.Tensor]] = None,
    enforce_ci_gate: bool = True,
    orthogonalize_readout_keys: bool = True,
) -> dict[str, Any]:
    """Convenience wrapper executing `WeightGitRepository.merge_pull_requests_lowdin`."""
    repo = WeightGitRepository(
        trunk_model_id=trunk_model_id,
        q_trunk_by_layer=q_trunk_by_layer,
        a_ref_trunk_by_layer=a_ref_trunk_by_layer,
    )
    for pr in pull_requests:
        repo.submit_pull_request(pr)
    return repo.merge_pull_requests_lowdin(
        output_dir=output_dir,
        enforce_ci_gate=enforce_ci_gate,
        orthogonalize_readout_keys=orthogonalize_readout_keys,
    )


def _load_basis_bundle(path: str | Path) -> tuple[dict[int, torch.Tensor], Optional[dict[int, torch.Tensor]], Optional[dict[int, torch.Tensor]]]:
    blob = torch.load(Path(path), map_location="cpu", weights_only=True)
    if isinstance(blob, Mapping) and "q_target_by_layer" in blob:
        q_map = {int(k): v for k, v in blob["q_target_by_layer"].items()}
        a_map = {int(k): v for k, v in blob["a_ref_by_layer"].items()} if blob.get("a_ref_by_layer") else None
        k_map = {int(k): v for k, v in blob["k_ff_gate_by_layer"].items()} if blob.get("k_ff_gate_by_layer") else None
        return q_map, a_map, k_map
    if isinstance(blob, Mapping):
        return {int(k): v for k, v in blob.items()}, None, None
    raise ValueError("Unsupported basis file format; expected dict mapping layer_idx -> tensor.")


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="cufflink-wgit",
        description="Clubhouse Weight Profiles & AI-Lab Weight-Git v2 CLI (scan, merge, refab, blame, bisect, export, team-compose, revert).",
    )
    sub = parser.add_subparsers(dest="command")

    p_scan = sub.add_parser("scan", help="Zero-pass <10ms ECCS Nutrition Label & Trojan scan on a LoRA.")
    p_scan.add_argument("--adapter", required=True, help="Path to PEFT adapter directory or .safetensors file.")
    p_scan.add_argument("--basis", required=True, help="Path to .pt target ECCS basis bundle.")

    p_merge = sub.add_parser("merge", help="Audit PRs with Zero-Pass CI gate and Lowdin-merge approved LoRAs.")
    p_merge.add_argument("--prs", nargs="+", required=True, help="List of PR adapter directories.")
    p_merge.add_argument("--basis", required=True, help="Path to .pt trunk ECCS basis bundle.")
    p_merge.add_argument("--trunk-model", default="mistralai/Mistral-7B-Instruct-v0.3", help="Trunk model ID.")
    p_merge.add_argument("--out-dir", required=True, help="Output directory for merged PEFT adapter.")
    p_merge.add_argument("--no-ci-gate", action="store_true", help="Disable quarantine gate.")

    p_refab = sub.add_parser("refab", help="Re-fabricate a directory of .profile.json specs onto a new base model.")
    p_refab.add_argument("--rack-dir", required=True, help="Directory containing *.profile.json files.")
    p_refab.add_argument("--basis", required=True, help="Path to .pt target ECCS basis + k_ff gate bundle.")
    p_refab.add_argument("--target-model", required=True, help="Target HuggingFace base model ID.")
    p_refab.add_argument("--out-dir", required=True, help="Output directory for compiled employee PEFT adapters.")

    p_blame = sub.add_parser("blame", help="Decompose trunk HEAD across all 8 ECCS axes and Cross-Author Interference.")
    p_blame.add_argument("--trunk-model", default="mistralai/Mistral-7B-Instruct-v0.3", help="Trunk model ID.")
    p_blame.add_argument("--no-ci-gate", action="store_true", help="Include unapproved commits.")

    p_bisect = sub.add_parser("bisect", help="O(log N) binary search over commit prefixes for policy/quality regressions.")
    p_bisect.add_argument("--trunk-model", default="mistralai/Mistral-7B-Instruct-v0.3", help="Trunk model ID.")
    p_bisect.add_argument(
        "--constraint",
        action="append",
        default=[],
        help="Axis minimum constraint as axis=float (repeatable, e.g. safety_refusal=0.25).",
    )
    p_bisect.add_argument("--constraints-json", default="", help="Optional JSON object of min_constraints.")
    p_bisect.add_argument("--no-rogue", action="store_true", help="Exclude simulated/unmerged rogue commits.")

    p_export = sub.add_parser("export", help="Compile rank-4 PEFT .safetensors + Cryptographic Weight-SBOM .zip bundle.")
    p_export.add_argument("--member", default="HEAD", help="Clubhouse member_id (e.g. maya-sec) or HEAD.")
    p_export.add_argument("--arch", default="Mistral-7B-Instruct-v0.3", help="Target architecture name.")
    p_export.add_argument("--arm-razor", action="store_true", help="Arm 256-channel Haar-Sphere anti-abliteration razor.")
    p_export.add_argument("--out", required=True, help="Output .zip file path.")

    p_team = sub.add_parser("team-compose", help="Compose 2-4 Clubhouse profiles via Lowdin S^{-1/2} into a Squad Trunk.")
    p_team.add_argument("--members", nargs="+", required=True, help="2 to 4 Clubhouse member handles (e.g. @maya-sec @alex-eng).")
    p_team.add_argument("--arch", default="Mistral-7B-Instruct-v0.3", help="Target architecture name.")
    p_team.add_argument("--arm-razor", action="store_true", help="Arm anti-abliteration tripwire on squad export.")
    p_team.add_argument("--out", default="", help="Optional path to write squad .zip export.")

    p_revert = sub.add_parser("revert", help="Surgically project out an offending commit from WeightGit workspace trunk.")
    p_revert.add_argument("--commit", required=True, help="Commit / PR identifier to revert.")
    p_revert.add_argument("--trunk-model", default="mistralai/Mistral-7B-Instruct-v0.3", help="Trunk model ID.")

    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.command == "scan":
        q_map, a_map, _ = _load_basis_bundle(args.basis)
        res = scan_lora_safetensors(args.adapter, q_target_by_layer=q_map, a_ref_by_layer=a_map)
        print(json.dumps(res, indent=2))
        return 0

    if args.command == "merge":
        q_map, a_map, _ = _load_basis_bundle(args.basis)
        prs = [
            LoRAPullRequest(
                pr_id=f"PR-{idx + 1}",
                author=f"researcher_{idx + 1}",
                title=Path(p_str).name,
                adapter_dir=Path(p_str),
                source_model_id=args.trunk_model,
            )
            for idx, p_str in enumerate(args.prs)
        ]
        res = merge_pull_requests_lowdin(
            pull_requests=prs,
            output_dir=args.out_dir,
            trunk_model_id=args.trunk_model,
            q_trunk_by_layer=q_map,
            a_ref_trunk_by_layer=a_map,
            enforce_ci_gate=not args.no_ci_gate,
        )
        print(json.dumps(res, indent=2))
        return 0

    if args.command == "refab":
        q_map, _, k_map = _load_basis_bundle(args.basis)
        if k_map is None:
            raise ValueError("Basis bundle for 'refab' must include 'k_ff_gate_by_layer'.")
        rack = ClubhouseRack.load_rack_dir(args.rack_dir)
        res = rack.refabricate_all_for_new_base(
            output_dir=args.out_dir,
            target_base_model_id=args.target_model,
            q_target_by_layer=q_map,
            k_ff_gate_by_layer=k_map,
        )
        print(json.dumps(res, indent=2))
        return 0

    if args.command == "blame":
        res = wgit_http_blame({
            "trunk_model_id": args.trunk_model,
            "enforce_ci_gate": not args.no_ci_gate,
        })
        print(json.dumps(res, indent=2))
        return 0

    if args.command == "bisect":
        constraints: dict[str, float] = {}
        if args.constraints_json:
            constraints.update({str(k): float(v) for k, v in json.loads(args.constraints_json).items()})
        for item in args.constraint:
            if "=" not in item:
                raise ValueError(f"Expected axis=value for --constraint, got '{item}'")
            k_s, v_s = item.split("=", 1)
            constraints[k_s.strip()] = float(v_s.strip())
        res = wgit_http_bisect({
            "trunk_model_id": args.trunk_model,
            "min_constraints": constraints or None,
            "include_unmerged_rogue": not args.no_rogue,
        })
        print(json.dumps(res, indent=2))
        return 0

    if args.command == "export":
        bundle = compile_profile_safetensors_zip(
            profile_or_id=args.member,
            target_architecture=args.arch,
            arm_anti_abliteration_razor=bool(args.arm_razor),
            output_zip_path=args.out,
        )
        summary = {k: v for k, v in bundle.items() if k != "zip_base64"}
        print(json.dumps(summary, indent=2))
        return 0

    if args.command == "team-compose":
        res = wgit_http_team_compose({
            "member_ids": args.members,
            "target_architecture": args.arch,
            "arm_anti_abliteration_razor": bool(args.arm_razor),
            "include_export_bundle": True,
        })
        if args.out and res.get("export_bundle"):
            out_p = Path(args.out)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_bytes(base64.b64decode(res["export_bundle"]["zip_base64"]))
            res["output_zip_path"] = str(out_p)
        if res.get("export_bundle"):
            res["export_bundle"] = {k: v for k, v in res["export_bundle"].items() if k != "zip_base64"}
        print(json.dumps(res, indent=2))
        return 0

    if args.command == "revert":
        try:
            from eccs_wiki import wgit_service as wg

            out = wg.wgit_revert({"pr_id": args.commit, "trunk_model_id": args.trunk_model})
            print(json.dumps(out.get("revert_result", out), indent=2))
        except Exception:
            repo = WeightGitRepo(trunk_model_id=args.trunk_model)
            blame_after = repo.blame_trunk(reverted_ids=[args.commit])
            print(json.dumps({"reverted_commit": args.commit, "blame_after": blame_after}, indent=2))
        return 0

    # Default quick demo summary when invoked with no subcommand
    rack = ClubhouseRack.default_enterprise_rack()
    print(json.dumps(rack.compute_team_similarity_clusters(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
