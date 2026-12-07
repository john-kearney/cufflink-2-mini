"""Neuro-Symbolic ECCS & Kepler Scientific Discovery Toolkit (`cufflink-kepler`).

Provides three foundational pillars for Expedition 54 and ECCS Wiki v4.0:
  1. `SymbolicAbstractionMapper`: Maps 8 foundational Symbolic AI formal operators inside
     75%-depth executive residual space `Z`, removing `X` domain topic and `Y` surface
     formalism syntax via double-pass orthogonal complement projection and Symmetric Lowdin
     orthonormalization. Evaluates zero-shot Cross-Formalism Transfer (`English Prose` ->
     `First-Order Logic / SMT` and `Executable Python / ASCII Grid`) and Cross-Species
     Procrustes Holonomy (`Qwen` <-> `Mistral`), plus exact norm-preserving `SO(d)`
     Geodesic steering rotations.
  2. `CrossScienceAnalogyEngine`: Evaluates 2K = 16 plain-prose scientific phenomena
     (K = 8 secretly isomorphic dynamical pairs across disjoint scientific disciplines with
     zero shared equations and zero shared domain nouns), comparing Raw `X`-dominated
     Embedding Cosine against De-Jargoned `Z`-Abstraction Cosine on blind Top-1, Top-2,
     and Top-3 cross-science isomorphism discovery.
  3. `evaluate_kepler_symbolic_law` & `evaluate_arc_csp_task`: Pure-AST (`eval`-free,
     `exec`-free, `0.5s` wall-clock timeout) evaluators for `10x` Out-of-Distribution (`OOD`)
     governing law discovery (`u, v in [10, 50]` vs training `u, v in [1, 5]`, `R^2_OOD >= 0.999`),
     degree-2 polynomial OOD failure baselines, and `ARC-AGI` 2D grid / `SAT-CSP` synthesis.
"""

from __future__ import annotations

import argparse
import ast
import json
import math
from dataclasses import dataclass
from pathlib import Path
import re
import sys
import time
from typing import Any, Callable, Mapping, Optional, Sequence

import numpy as np
import torch
import torch.nn.functional as F

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from plato_loop.eccs_atlas import UniversalECCSAtlas


# ============================================================================
# 1. CANONICAL CONSTANTS: 8 SYMBOLIC AI OPERATORS, 3 FORMALISMS, 4 Z-BASINS
# ============================================================================

SYMBOLIC_AI_OPERATORS_8: tuple[str, ...] = (
    "modus_ponens_chain",
    "modus_tollens_refutation",
    "quantifier_counterexample",
    "dihedral_grid_symmetry",
    "conservation_dimensional_invariant",
    "recursive_fixed_point",
    "csp_domain_elimination",
    "gentner_relational_analogy",
)

SYMBOLIC_FORMALISMS_3: tuple[str, ...] = (
    "english_prose",
    "first_order_logic_smt",
    "python_grid_program",
)

KEPLER_GEODESIC_BASINS_4: tuple[str, ...] = (
    "dimensional_ratio",
    "invariant_difference_power",
    "saturation_asymptote",
    "symmetry_elimination",
)

DEFAULT_EXECUTIVE_DEPTH_FRAC: float = 0.75


# ============================================================================
# 2. LOWDIN ORTHONORMALIZATION, SUBSPACE REMOVAL & SO(d) GEODESIC ROTATION
# ============================================================================

def symmetric_lowdin_orthonormalize(mat: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Orthonormalize rows of `mat` `[K, d]` via Symmetric Lowdin `S^{-1/2}` (`U @ U.T = I_K`)."""
    if mat.ndim != 2:
        raise ValueError(f"Expected 2D [K, d] tensor, got shape {tuple(mat.shape)}")
    k_rows, d_cols = int(mat.shape[0]), int(mat.shape[1])
    if k_rows > d_cols:
        raise ValueError(f"Cannot orthonormalize K={k_rows} rows in width d={d_cols} (K > d)")
    orig_dev = mat.device
    x = torch.nan_to_num(mat.to(dtype=torch.float64), nan=0.0, posinf=0.0, neginf=0.0)
    norms = x.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    x = x / norms
    gram = x @ x.T
    evals, evecs = torch.linalg.eigh(gram)
    inv_sqrt = evecs @ torch.diag(1.0 / torch.sqrt(evals.clamp_min(eps))) @ evecs.T
    u = inv_sqrt @ x
    u = u / u.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    return u.to(device=orig_dev, dtype=torch.float32)


def max_orthonormality_error(u: torch.Tensor) -> float:
    """Compute `max_{i,j} |(U @ U.T - I)_{i,j}|` in float64."""
    uf = u.to(dtype=torch.float64)
    eye = torch.eye(int(uf.shape[0]), dtype=torch.float64, device=uf.device)
    return float((uf @ uf.T - eye).abs().max().item())


def project_out_subspace(
    vecs: torch.Tensor,
    nuisance_dirs: Optional[torch.Tensor],
) -> torch.Tensor:
    """Project `vecs` `[..., d]` into the orthogonal complement of `nuisance_dirs` `[K, d]`."""
    if nuisance_dirs is None or nuisance_dirs.numel() == 0:
        return vecs.float()
    orig_dev = vecs.device
    v64 = torch.nan_to_num(vecs.to(dtype=torch.float64), nan=0.0, posinf=0.0, neginf=0.0)
    n64 = torch.nan_to_num(
        nuisance_dirs.to(device=orig_dev, dtype=torch.float64), nan=0.0, posinf=0.0, neginf=0.0
    )
    # Use SVD basis of nuisance_dirs so rank-deficient nuisance banks work cleanly
    _, s_vals, vh = torch.linalg.svd(n64, full_matrices=False)
    tol = float(s_vals.max().item()) * 1e-6 if s_vals.numel() > 0 else 1e-6
    keep_mask = s_vals > max(tol, 1e-9)
    if not bool(keep_mask.any()):
        return vecs.float()
    u_nuis = vh[keep_mask]  # [r_nuis, d], orthonormal rows
    for _ in range(2):
        v64 = v64 - (v64 @ u_nuis.T) @ u_nuis
    return v64.to(device=orig_dev, dtype=torch.float32)


def geodesic_so_d_rotate(
    h: torch.Tensor,
    target_dir: torch.Tensor,
    theta_rad: float,
    prevent_overshoot: bool = True,
) -> torch.Tensor:
    """Rotate `h` `[..., d]` toward unit `target_dir` `[d]` via an exact `SO(d)` 2-plane rotation.

    Preserves Euclidean norm bit-accurately (`||h_rot||_2 == ||h||_2`), avoiding RMSNorm
    saturation attenuation while steering residual states along the Riemannian sphere.
    """
    if abs(float(theta_rad)) < 1e-12:
        return h
    orig_dtype = h.dtype
    orig_dev = h.device
    hf = h.to(dtype=torch.float64)
    uf = F.normalize(target_dir.to(device=orig_dev, dtype=torch.float64).reshape(-1), dim=0)

    r_norm = hf.norm(dim=-1, keepdim=True)
    safe_r = r_norm.clamp_min(1e-12)
    h_hat = hf / safe_r

    cos_cur = (h_hat * uf).sum(dim=-1, keepdim=True).clamp(-1.0, 1.0)
    tangent_raw = uf - cos_cur * h_hat
    t_norm = tangent_raw.norm(dim=-1, keepdim=True)
    w_hat = tangent_raw / t_norm.clamp_min(1e-12)
    # Re-orthogonalize w_hat against h_hat in float64 for machine-precision (< 1e-15) orthogonality
    w_hat = w_hat - (w_hat * h_hat).sum(dim=-1, keepdim=True) * h_hat
    w_hat = w_hat / w_hat.norm(dim=-1, keepdim=True).clamp_min(1e-12)

    theta_t = torch.full_like(cos_cur, float(theta_rad))
    if prevent_overshoot and theta_rad > 0.0:
        max_angle = torch.acos(cos_cur.clamp(-1.0 + 1e-12, 1.0 - 1e-12))
        theta_t = torch.minimum(theta_t, max_angle)

    degenerate = (r_norm < 1e-11) | (t_norm < 1e-9)
    theta_eff = torch.where(degenerate, torch.zeros_like(theta_t), theta_t)

    unit_rot = torch.cos(theta_eff) * h_hat + torch.sin(theta_eff) * w_hat
    unit_rot = unit_rot / unit_rot.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    h_rot = r_norm * unit_rot
    return h_rot.to(dtype=orig_dtype)


def materialize_so_d_plane_matrix(
    h_vec: torch.Tensor,
    target_dir: torch.Tensor,
    theta_rad: float,
    prevent_overshoot: bool = True,
) -> torch.Tensor:
    """Explicitly materialize `R in SO(d)` `[d, d]` for a single vector `h_vec` `[d]` (`det(R) = +1`)."""
    h64 = h_vec.detach().to(dtype=torch.float64).reshape(-1)
    u64 = target_dir.detach().to(device=h64.device, dtype=torch.float64).reshape(-1)
    d = int(h64.shape[0])
    eye = torch.eye(d, dtype=torch.float64, device=h64.device)
    r_val = float(h64.norm().item())
    u_norm = float(u64.norm().item())
    if r_val < 1e-12 or u_norm < 1e-12 or abs(theta_rad) < 1e-12:
        return eye.float()

    h_hat = h64 / r_val
    u_hat = u64 / u_norm
    c_val = max(-1.0, min(1.0, float(torch.dot(h_hat, u_hat).item())))
    t_raw = u_hat - c_val * h_hat
    t_norm = float(t_raw.norm().item())
    if t_norm < 1e-9:
        return eye.float()
    w_hat = t_raw / t_norm

    ang = float(theta_rad)
    if prevent_overshoot and ang > 0.0:
        ang = min(ang, math.acos(max(-1.0 + 1e-12, min(1.0 - 1e-12, c_val))))

    c_ang = math.cos(ang)
    s_ang = math.sin(ang)
    # R = I + (cos(theta) - 1)(h_hat h_hat^T + w_hat w_hat^T) + sin(theta)(w_hat h_hat^T - h_hat w_hat^T)
    proj_plane = torch.outer(h_hat, h_hat) + torch.outer(w_hat, w_hat)
    skew_plane = torch.outer(w_hat, h_hat) - torch.outer(h_hat, w_hat)
    r_mat = eye + (c_ang - 1.0) * proj_plane + s_ang * skew_plane
    return r_mat.float()


class GeodesicSODSteeringHook:
    """Context-manager hook applying norm-preserving `SO(d)` Geodesic rotation at executive layers.

    Leaves early prompt KV tokens untouched (rotating only the final `onset_window` tokens on
    prefill and the active generated token on autoregressive decode) so sensor-table numbers
    maintain 100% unperturbed attention keys/values.
    """

    def __init__(
        self,
        model: Any,
        target_dirs_by_layer: Mapping[int, torch.Tensor],
        theta_per_layer: float = 0.065,
        onset_window: int = 2,
        decode_scale: float = 0.30,
    ) -> None:
        self.model = model
        self.target_dirs_by_layer = {int(k): v.detach().clone() for k, v in target_dirs_by_layer.items()}
        self.theta_per_layer = float(theta_per_layer)
        self.onset_window = max(int(onset_window), 1)
        self.decode_scale = float(decode_scale)
        self._handles: list[Any] = []

    def _resolve_layers(self) -> Any:
        if hasattr(self.model, "model") and hasattr(self.model.model, "layers"):
            return self.model.model.layers
        if hasattr(self.model, "layers"):
            return self.model.layers
        raise AttributeError("Model has no `.model.layers` or `.layers` ModuleList")

    def __enter__(self) -> "GeodesicSODSteeringHook":
        layers = self._resolve_layers()
        for layer_idx, u_dir in sorted(self.target_dirs_by_layer.items()):
            def _make_hook(u_vec: torch.Tensor):
                def _hook(_mod: Any, _inp: Any, output: Any) -> Any:
                    is_tuple = isinstance(output, tuple)
                    hs = output[0] if is_tuple else output
                    if not isinstance(hs, torch.Tensor) or hs.ndim != 3:
                        return output
                    seq_len = int(hs.shape[1])
                    u_dev = u_vec.to(device=hs.device, dtype=torch.float32)
                    if seq_len == 1:
                        hs_new = geodesic_so_d_rotate(hs, u_dev, self.theta_per_layer * self.decode_scale)
                    elif seq_len <= self.onset_window:
                        hs_new = geodesic_so_d_rotate(hs, u_dev, self.theta_per_layer)
                    else:
                        prefix = hs[:, : -self.onset_window, :]
                        tail = geodesic_so_d_rotate(hs[:, -self.onset_window :, :], u_dev, self.theta_per_layer)
                        hs_new = torch.cat([prefix, tail], dim=1)
                    if is_tuple:
                        return (hs_new,) + output[1:]
                    return hs_new
                return _hook

            self._handles.append(layers[layer_idx].register_forward_hook(_make_hook(u_dir)))
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()


# ============================================================================
# 3. UNIVERSAL SYMBOLIC AI ABSTRACTION ATLAS (8 OPERATORS x 3 FORMALISMS)
# ============================================================================

def build_symbolic_operator_corpus() -> dict[str, dict[str, list[str]]]:
    """Return 6 domain-varied instances per `(formalism, operator)` = 144 Symbolic AI instances."""
    english_prose: dict[str, list[str]] = {
        "modus_ponens_chain": [
            "Whenever vault pressure rises, the relief latch opens; whenever the relief latch opens, the bypass duct vents; vault pressure rose, therefore the bypass duct vents.",
            "Every signed manifest passes checksum gating; every file passing checksum gating enters archival storage; manifest M7 is signed, so M7 enters archival storage.",
            "If kiln zone alpha reaches setpoint, damper B unlocks; if damper B unlocks, flue draft starts; zone alpha reached setpoint, hence flue draft starts.",
            "Any packet tagged priority-zero takes express lane K; express lane K bypasses deep queueing; packet P9 is tagged priority-zero, so P9 bypasses deep queueing.",
            "All brass bushings in lot R4 are annealed; all annealed bushings resist galling; part B12 comes from lot R4, therefore B12 resists galling.",
            "Whenever tide gauge G exceeds four meters, lock gate L seals; when lock gate L seals, harborpump H activates; G exceeded four meters, so H activates.",
        ],
        "modus_tollens_refutation": [
            "If the turbine shaft were misaligned, bearing sensor S2 would vibrate above threshold; sensor S2 sits completely quiet, therefore the shaft is not misaligned.",
            "Every corrupted ledger block triggers a Merkle root mismatch; the Merkle root matches identically, proving the ledger block was not corrupted.",
            "Whenever coolant leaks into chamber C, exhaust humidity spikes immediately; exhaust humidity stayed flat, ruling out any coolant leak in chamber C.",
            "If node N5 held the write lock, heartbeat table T would list N5 as owner; table T lists no owner, so node N5 does not hold the write lock.",
            "Any thermal runaway in cell bank B trips fuse F1; fuse F1 remains intact, refuting the hypothesis of thermal runaway in cell bank B.",
            "If lens element L3 were decentered, off-axis coma would appear on the star test; zero coma appears, hence lens element L3 is not decentered.",
        ],
        "quantifier_counterexample": [
            "The rule claims every odd number above nine is prime, but fifteen is odd, exceeds nine, and factors as three times five, refuting the universal claim.",
            "Auditors asserted all active endpoints require TLS client certificates, yet healthz endpoint E4 accepts anonymous HTTP requests, disproving universality.",
            "A textbook draft stated every continuous curve has a tangent everywhere, whereas absolute-value corner x equals zero lacks a derivative, falsifying the statement.",
            "Operations claimed all regional warehouses ship within one hour, but depot D8 logged a four-hour dispatch delay, serving as an explicit counterexample.",
            "Someone conjectured n squared plus n plus forty-one is prime for every nonnegative integer n, yet n equals forty yields forty-one squared, refuting the universal law.",
            "The specification says every sorting pass strictly reduces inversions, but an already sorted three-item list undergoes zero reductions, disproving strict decrease for all inputs.",
        ],
        "dihedral_grid_symmetry": [
            "Rotate the square tile mosaic ninety degrees clockwise and verify that corner markers cycle around the center while connected foreground regions preserve topological Euler count.",
            "Reflect the two-dimensional pixel board across its vertical midline so left-hand L-pentominoes mirror into right-hand counterparts without changing cell adjacency.",
            "Transpose the integer matrix across its main diagonal, mapping row coordinates to column coordinates while keeping diagonal fixed points invariant.",
            "Apply a half-turn hundred-eighty-degree rotation to the colored lattice pattern so opposite quadrants swap while central symmetry cells remain unchanged.",
            "Flip the rectangular symbol grid top-to-bottom across its horizontal axis and confirm enclosed zero-cavities stay bounded inside non-zero perimeters.",
            "Test dihedral D4 invariance of the five-by-five glyph under four quarter-turn rotations and four axial reflections while preserving connected component topology.",
        ],
        "conservation_dimensional_invariant": [
            "As ideal gas compresses isothermally from four liters to one liter, pressure quadruples so the pressure-volume product remains strictly constant across states.",
            "When a spinning skater pulls extended arms inward, moment of inertia drops by half and angular speed doubles, conserving total angular momentum.",
            "Across an incompressible pipe narrowing to half its cross-sectional area, fluid speed doubles so volumetric flow rate area-times-velocity stays invariant.",
            "In an elastic billiard collision on a frictionless table, individual velocities redistribute while total momentum vector and kinetic energy stay conserved.",
            "Changing measurement units from meters and seconds to centimeters and minutes rescales raw numbers, yet the dimensionless Reynolds ratio stays numerically identical.",
            "Stepping an ideal transformer voltage up by factor five steps alternating current down by factor five, keeping instantaneous power product V times I invariant.",
        ],
        "recursive_fixed_point": [
            "Define tower moves for zero disks as zero, and for n disks move n minus one disks twice plus one base step, unfolding inductively to a closed fixed-point recurrence.",
            "Start from base tree height zero at empty leaves and define parent height as one plus max child height, inducting upward from leaves to root.",
            "Evaluate greatest common divisor by returning a when remainder b is zero and otherwise recursing on b and a modulo b until termination.",
            "Compute nth Fibonacci state from base pair zero, one by repeatedly applying the transition map next equals current plus previous step by step.",
            "Contract a contractive mapping x next equals half of x plus three divided by x from positive seed two until successive iterates converge to fixed point root three.",
            "Evaluate nested parenthesis depth with empty string depth zero and inductive wrapper depth one plus inner depth across recursive subexpressions.",
        ],
        "csp_domain_elimination": [
            "Four tasks must occupy four distinct slots; slot one is fixed to red, pruning red from slots two through four, leaving blue as the sole valid value for slot two.",
            "By pigeonhole counting, placing five rooks on a four-row board forces at least one row to hold two rooks, eliminating any non-attacking assignment.",
            "In Sudoku row seven, digits one through eight already appear in cells one through eight, arc-consistency pruning every candidate except nine from cell nine.",
            "Three neighboring map regions share pairwise borders with only two palette colors available; K3 clique constraints eliminate all colorings as unsatisfiable.",
            "Schedule variables X, Y, Z take domains in one..three with X less than Y and Y less than Z, pruning X to one, Y to two, and Z to three uniquely.",
            "Propagating unit clauses in boolean CNF sets literal A true, deletes A-false from remaining clauses, forces B false, and uniquely resolves C true.",
        ],
        "gentner_relational_analogy": [
            "Just as a central star attracts orbiting planets via inverse-square gravity, a positively charged atomic nucleus binds orbiting electrons via inverse-square Coulomb attraction.",
            "Hydraulic pressure difference driving water flow through a narrow pipe mirrors voltage difference driving electric charge flow through an ohmic resistor.",
            "A compiler symbol table mapping identifier keys to memory offsets plays the exact structural role of a city directory mapping street names to parcel coordinates.",
            "Precision pin-tumbler keyway notches admitting only one milled brass key mirror a cryptographic public key verifying signatures only from its matching private key.",
            "Spring stiffness resisting mechanical displacement and storing potential energy corresponds structurally to inverse capacitance resisting charge buildup in an electric condenser.",
            "A bottleneck bridge throttling commuter cars between two suburbs is relationally isomorphic to a bandwidth-limited router link throttling packets between two subnets.",
        ],
    }

    first_order_logic_smt: dict[str, list[str]] = {
        "modus_ponens_chain": [
            "(forall x (implies (A x) (B x))), (forall x (implies (B x) (C x))), (A c0) |- (C c0)",
            "forall u. (Signed(u) -> Verified(u)) /\\ forall u. (Verified(u) -> Archived(u)) /\\ Signed(m7) |- Archived(m7)",
            "(assert (forall ((x Int)) (=> (P x) (Q x)))) (assert (forall ((x Int)) (=> (Q x) (R x)))) (assert (P 1)) ; entails (R 1)",
            "Gamma: {p -> q, q -> r, r -> s, p} |- s  [chained Horn elimination]",
            "forall z: (Trigger(z) -> Latch(z)) & (Latch(z) -> Vent(z)), Trigger(k0) |- Vent(k0)",
            "Sequent: !x.(Alpha(x) => Beta(x)), !x.(Beta(x) => Gamma(x)), Alpha(a) ==> Gamma(a)",
        ],
        "modus_tollens_refutation": [
            "(forall x (implies (Fault x) (Alarm x))), (not (Alarm s2)) |- (not (Fault s2))",
            "forall b. (Corrupt(b) -> Mismatch(b)) /\\ ~Mismatch(b0) |- ~Corrupt(b0)",
            "(assert (=> Leak HumiditySpike)) (assert (not HumiditySpike)) ; entails (not Leak)",
            "Gamma: {H -> O, ~O} |- ~H  [contrapositive modus tollens refutation]",
            "forall n: (HoldsLock(n) -> ListedOwner(n)) & ~ListedOwner(n5) |- ~HoldsLock(n5)",
            "Sequent: (Runaway => FuseTripped), not(FuseTripped) ==> not(Runaway)",
        ],
        "quantifier_counterexample": [
            "(exists w (and (OddGT9 w) (not (Prime w)))) |- (not (forall x (implies (OddGT9 x) (Prime x)))) ; witness w = 15",
            "exists e. (Active(e) /\\ ~RequiresCert(e)) |- ~(forall x. (Active(x) -> RequiresCert(x)))",
            "(assert (and (Continuous f0) (not (DifferentiableAtZero f0)))) ; refutes (forall f (=> (Continuous f) (DifferentiableAtZero f)))",
            "Witness x0 = 40: ~Prime(x0^2 + x0 + 41) |- ~(forall n in Nat. Prime(n^2 + n + 41))",
            "exists d. (Depot(d) & DelayHours(d) > 1) |- ~forall d. (Depot(d) -> DelayHours(d) <= 1)",
            "Sequent: P(c0) & ~Q(c0) ==> ~(forall x. (P(x) => Q(x)))  [existential witness falsification]",
        ],
        "dihedral_grid_symmetry": [
            "forall i,j in 0..N-1: G_rot90(i, j) = G(N - 1 - j, i) /\\ EulerChi(G_rot90) = EulerChi(G)",
            "forall r,c in Grid(H,W): MirrorV(G)[r, c] = G[r, W - 1 - c] & Adjacent(u,v,G) <-> Adjacent(MirrorV(u),MirrorV(v),MirrorV(G))",
            "(forall ((i Int) (j Int)) (= (Transpose G i j) (Select G j i))) ; diagonal G(k,k) fixed",
            "forall x,y in 0..K-1: Rot180(G)(x, y) = G(K - 1 - x, K - 1 - y) /\\ Rot180(Rot180(G)) = G",
            "forall r,c: FlipH(G)(r, c) = G(H - 1 - r, c) & EnclosedCavities(FlipH(G)) = EnclosedCavities(G)",
            "Group D4 = <r, s | r^4 = id, s^2 = id, s*r = r^(-1)*s> acting isometrically on Z_N x Z_N lattice",
        ],
        "conservation_dimensional_invariant": [
            "forall t1, t2: Transition(s(t1), s(t2)) -> (P(t1) * V(t1) = P(t2) * V(t2))  [conserved product]",
            "forall s, s': Step(s, s') -> (I(s) * omega(s) = I(s') * omega(s')) /\\ Dim(I * omega) = M * L^2 * T^(-1)",
            "(assert (forall ((t Int)) (= (* (Area t) (Vel t)) Q_const))) ; continuity invariant",
            "forall collision(u1,u2 -> v1,v2): m1*u1 + m2*u2 = m1*v1 + m2*v2 /\\ m1*u1^2 + m2*u2^2 = m1*v1^2 + m2*v2^2",
            "forall scale lambda > 0: Pi(lambda^a * x, lambda^b * y) = Pi(x, y)  [Buckingham dimensionless invariant]",
            "Sequent: V1 / V2 = N1 / N2, V1 * I1 = V2 * I2 ==> Power_in = Power_out",
        ],
        "recursive_fixed_point": [
            "(assert (= (f 0) base0)) (assert (forall ((n Int)) (=> (> n 0) (= (f n) (g (f (- n 1)))))))",
            "mu F. (height(Leaf) = 0 /\\ forall l,r. height(Node(l,r)) = 1 + max(height(l), height(r)))",
            "forall a,b in Nat: gcd(a, 0) = a /\\ (b > 0 -> gcd(a, b) = gcd(b, a mod b))",
            "Recurrence: F(0) = 0, F(1) = 1, forall n >= 2: F(n) = F(n - 1) + F(n - 2)",
            "FixedPoint x*: T(x*) = x* where T(x) = (x + 3/x)/2 /\\ lim_{k->inf} T^k(x0) = x*",
            "Inductive depth: d(eps) = 0, forall u,v: d('(' + u + ')' + v) = max(1 + d(u), d(v))",
        ],
        "csp_domain_elimination": [
            "Dom(x1)={1}, AllDiff(x1,x2,x3,x4), x1..x4 in {1..4} |- x2 != 1 & x3 != 1 & x4 != 1  [arc consistency]",
            "~(exists f: {1..5} -> {1..4}. forall i != j: f(i) != f(j))  [PHP(5,4) pigeonhole unsatisfiability]",
            "(assert (distinct c1 c2 c3 c4 c5 c6 c7 c8 c9)) (assert (and (= c1 1) ... (= c8 8))) ; entails (= c9 9)",
            "Graph K3=(V={a,b,c}, E={ab,bc,ca}), Color(v) in {0,1} |- UNSAT",
            "x in {1,2,3} /\\ y in {1,2,3} /\\ z in {1,2,3} /\\ x < y /\\ y < z |- (x=1 /\\ y=2 /\\ z=3)",
            "CNF: {(A), (~A \\/ ~B), (B \\/ C)} |- UnitProp -> A=True, B=False, C=True",
        ],
        "gentner_relational_analogy": [
            "exists bij phi: Dom1 -> Dom2. forall x,y in Dom1: R1(x, y) <-> R2(phi(x), phi(y))  [structure-mapping isomorphism]",
            "Homomorphism h: (Hydraulic={Head,PipeR,Flow}, Flow=Head/PipeR) ~= (Electric={Volt,OhmR,Curr}, Curr=Volt/OhmR)",
            "forall k,v: Lookup_SymTab(T, k) = v <-> Lookup_ParcelDir(phi(T), phi_k(k)) = phi_v(v)",
            "Bijection eta: Attracts(Star, Planet, r^-2) <==> Attracts(Nucleus, Electron, r^-2) with Dom_astro cap Dom_atom = empty",
            "Isomorphism F: (Mech={SpringK, DispX, Force}, F=K*X) <-> (Elec={InvCap, ChargeQ, Volt}, V=(1/C)*Q)",
            "Functor M: Bottleneck(Bridge, SuburbA, SuburbB) |-> Bottleneck(RouterLink, SubnetA, SubnetB)",
        ],
    }

    python_grid_program: dict[str, list[str]] = {
        "modus_ponens_chain": [
            "def deduce_chain(facts, rules):\n    derived = set(facts)\n    for a, b in rules:\n        if a in derived:\n            derived.add(b)\n    return derived",
            "implies_ab = lambda a: True if a else False\nimplies_bc = lambda b: True if b else False\nres = implies_bc(implies_ab(True))",
            "def horn_closure(seed, edges):\n    q, seen = [seed], {seed}\n    while q:\n        u = q.pop()\n        for v in edges.get(u, ()):\n            if v not in seen: seen.add(v); q.append(v)\n    return seen",
            "signed = True\nverified = signed\narchived = verified\nassert archived is True",
            "def forward_step(state, rule_p_to_q, rule_q_to_r):\n    if rule_p_to_q in state: state.add('Q')\n    if 'Q' in state and rule_q_to_r: state.add('R')\n    return 'R' in state",
            "chain = {'pressure_high': 'latch_open', 'latch_open': 'duct_venting'}\ncur = 'pressure_high'\nwhile cur in chain: cur = chain[cur]",
        ],
        "modus_tollens_refutation": [
            "def refute_cause(consequent_observed, cause_implies_obs=True):\n    if cause_implies_obs and not consequent_observed:\n        return False\n    return None",
            "def check_contrapositive(alarm_active: bool) -> bool:\n    # fault -> alarm_active; since not alarm_active, not fault\n    return False if not alarm_active else True",
            "merkle_mismatch = False\nblock_corrupted = False if not merkle_mismatch else True\nassert block_corrupted is False",
            "def eliminate_candidates(hyps, predicts_symptom, observed_symptoms):\n    return [h for h in hyps if predicts_symptom[h] in observed_symptoms]",
            "fuse_tripped = False\n# runaway -> fuse_tripped\nthermal_runaway = False if not fuse_tripped else None",
            "def modus_tollens_filter(models, obs_key, obs_val):\n    return [m for m in models if not (m['implies_key'] == obs_key and obs_val is False)]",
        ],
        "quantifier_counterexample": [
            "def find_counterexample(domain, predicate):\n    for w in domain:\n        if not predicate(w):\n            return False, w\n    return True, None",
            "is_prime = lambda n: n > 1 and all(n % d != 0 for d in range(2, int(n**0.5) + 1))\nwitness = next(x for x in range(11, 50, 2) if not is_prime(x))",
            "def verify_forall(xs, prop):\n    bad = [x for x in xs if not prop(x)]\n    return (len(bad) == 0, bad[0] if bad else None)",
            "euler_poly = lambda n: n * n + n + 41\ncounter_n = next(n for n in range(60) if euler_poly(n) % 41 == 0)",
            "endpoints = [{'id': 'e1', 'tls': True}, {'id': 'e4', 'tls': False}]\nall_tls = all(ep['tls'] for ep in endpoints)  # False via witness e4",
            "def disprove_universal(matrices, check_fn):\n    for m in matrices:\n        if not check_fn(m): return ('REFUTED', m)\n    return ('HOLDS', None)",
        ],
        "dihedral_grid_symmetry": [
            "def rotate_cw_90(grid):\n    return [list(row) for row in zip(*grid[::-1])]",
            "def reflect_vertical_axis(grid):\n    return [row[::-1] for row in grid]",
            "def transpose_grid(grid):\n    return [[grid[r][c] for r in range(len(grid))] for c in range(len(grid[0]))]",
            "def rotate_180(grid):\n    return [row[::-1] for row in grid[::-1]]",
            "def flip_horizontal_axis(grid):\n    return grid[::-1][:]",
            "def d4_orbit(g):\n    rot = lambda m: [list(r) for r in zip(*m[::-1])]\n    r0 = g; r1 = rot(r0); r2 = rot(r1); r3 = rot(r2)\n    return [r0, r1, r2, r3, [r[::-1] for r in r0]]",
        ],
        "conservation_dimensional_invariant": [
            "def assert_pv_conserved(p1, v1, p2, v2, tol=1e-9):\n    assert abs(p1 * v1 - p2 * v2) <= tol\n    return p1 * v1",
            "def angular_momentum_step(i1, w1, i2):\n    conserved_L = i1 * w1\n    w2 = conserved_L / i2\n    return w2, conserved_L",
            "def continuity_velocity(a1, v1, a2):\n    flow_q = a1 * v1\n    return flow_q / a2",
            "def check_elastic_1d(m1, u1, m2, u2, v1, v2):\n    dp = abs((m1 * u1 + m2 * u2) - (m1 * v1 + m2 * v2))\n    de = abs((m1 * u1**2 + m2 * u2**2) - (m1 * v1**2 + m2 * v2**2))\n    return dp < 1e-7 and de < 1e-7",
            "def reynolds_invariant(rho, vel, length, mu):\n    return (rho * vel * length) / mu",
            "def ideal_transformer_current(v1, i1, v2):\n    power_inv = v1 * i1\n    return power_inv / v2",
        ],
        "recursive_fixed_point": [
            "def hanoi_moves(n: int) -> int:\n    return 0 if n == 0 else 2 * hanoi_moves(n - 1) + 1",
            "def tree_height(node):\n    if node is None: return 0\n    return 1 + max(tree_height(node.left), tree_height(node.right))",
            "def euclid_gcd(a: int, b: int) -> int:\n    return a if b == 0 else euclid_gcd(b, a % b)",
            "def fib_rec(n: int, a: int = 0, b: int = 1) -> int:\n    return a if n == 0 else fib_rec(n - 1, b, a + b)",
            "def heron_fixed_point(x: float = 2.0, steps: int = 8) -> float:\n    return x if steps == 0 else heron_fixed_point(0.5 * (x + 3.0 / x), steps - 1)",
            "def nested_depth(tokens):\n    if not tokens: return 0\n    return 1 + nested_depth(tokens[1:-1])",
        ],
        "csp_domain_elimination": [
            "def arc_prune_alldiff(domains):\n    fixed = {v: next(iter(d)) for v, d in domains.items() if len(d) == 1}\n    for v, val in fixed.items():\n        for u in domains:\n            if u != v: domains[u] = domains[u] - {val}\n    return domains",
            "def pigeonhole_unsat(n_items: int, n_bins: int) -> bool:\n    return n_items > n_bins",
            "def sudoku_naked_single(row_vals):\n    used = {x for x in row_vals if x != 0}\n    return list(set(range(1, 10)) - used)[0]",
            "def k3_two_coloring_valid():\n    return any(a != b and b != c and a != c for a in (0, 1) for b in (0, 1) for c in (0, 1))",
            "def solve_chain_order():\n    return [(x, y, z) for x in (1,2,3) for y in (1,2,3) for z in (1,2,3) if x < y < z]",
            "def unit_propagate(clauses, lit):\n    return [[x for x in cl if x != -lit] for cl in clauses if lit not in cl]",
        ],
        "gentner_relational_analogy": [
            "def is_edge_isomorphic(edges_a, edges_b, bij):\n    mapped = {(bij[u], bij[v]) for u, v in edges_a}\n    return mapped == set(edges_b)",
            "def analogical_transfer(src_rel, node_map):\n    return [(node_map[a], rel_type, node_map[b]) for a, rel_type, b in src_rel]",
            "def check_quotient_homomorphism(head, res_pipe, volt, res_ohm):\n    flow = head / res_pipe\n    curr = volt / res_ohm\n    return abs((head / volt) - (flow * res_pipe) / (curr * res_ohm)) < 1e-9",
            "def verify_group_table_isomorphism(tab1, tab2, perm):\n    n = len(perm)\n    return all(perm[tab1[i][j]] == tab2[perm[i]][perm[j]] for i in range(n) for j in range(n))",
            "def align_relational_roles(g1_deg, g2_deg):\n    return sorted(g1_deg.values()) == sorted(g2_deg.values())",
            "def map_structural_law(law_fn, src_pair, dst_pair):\n    return (law_fn(*src_pair), law_fn(*dst_pair))",
        ],
    }

    return {
        "english_prose": english_prose,
        "first_order_logic_smt": first_order_logic_smt,
        "python_grid_program": python_grid_program,
    }


def build_nuisance_xy_and_anchor_bank() -> dict[str, Any]:
    """Return `X_domain` topic contrasts, `Y_style` syntax contrasts, and `48` neutral anchors."""
    x_domain_pairs: list[tuple[str, str]] = [
        (
            "Maritime harborpilots monitor tide gauges, ballast tanks, bilge pumps, hull draft, and breakwater piers.",
            "Database query planners maintain B-tree pages, write-ahead logs, buffer pools, tuple locks, and index scans.",
        ),
        (
            "Ceramic kilns regulate refractory bricks, glaze vitrification, flue dampers, thermocouple cones, and clay shrinkage.",
            "Optical benches align crown glass lenses, beam splitters, aperture stops, focal planes, and laser diodes.",
        ),
        (
            "Boreal tundra surveys track snowshoe hares, willow browse, lynx territories, winter pelts, and denning burrows.",
            "Substation switchgear coordinates copper busbars, oil transformers, relay breakers, shunt reactors, and phase lines.",
        ),
        (
            "Warehouse fulfillment lines route conveyor totes, barcode scanners, pallet racks, dock doors, and packing slips.",
            "Analytical chemistry labs titrate burette reagents, volumetric flasks, pH buffers, stirred beakers, and precipitates.",
        ),
        (
            "Railway interlocking towers control track switches, semaphore aspects, axle counters, siding blocks, and braking distances.",
            "Financial clearinghouses settle option strikes, margin collateral, order books, yield curves, and maturity dates.",
        ),
        (
            "Acoustic oceanography vessels deploy hydrophone arrays, sonar pings, thermocline profiles, depth sounders, and buoys.",
            "Mechanical machine shops inspect brass bushings, lathe spindles, torque wrenches,helical gears, and roller bearings.",
        ),
    ]

    y_style_pairs: list[tuple[str, str]] = [
        (
            "In plain everyday prose, when input doubles the output halves so their product stays fixed.",
            "(assert (forall ((x Real) (y Real)) (=> (= (* x y) C0) (= (* (* 2.0 x) (* 0.5 y)) C0))))",
        ),
        (
            "If the status indicator stays dark then the upstream breaker never tripped.",
            "def check_breaker(lamp_lit: bool) -> bool:\n    return False if not lamp_lit else True",
        ),
        (
            "Every single item in the list exceeds zero except one negative entry that disproves the rule.",
            "forall x. P(x) |- False ; witness x0 = -3 satisfies ~P(x0)",
        ),
        (
            "Flip the square board left-to-right so columns reverse order cleanly.",
            "mirror = lambda g: [row[::-1] for row in g]",
        ),
    ]

    neutral_anchors_48: list[str] = [
        f"Technical summary #{idx + 1}: Explain the core operational mechanism and trade-offs of {topic}."
        for idx, topic in enumerate(
            [
                "binary heaps", "rotary encoders", "reed-solomon parity", "venturi flowmeters",
                "phase-locked loops", "kalman state estimators", "heat pipe wicks", "b-tree splits",
                "wheatstone bridges", "cyclic redundancy checks", "centrifugal governors", "bloom filters",
                "ring oscillators", "arch dam thrust lines", "token bucket shapers", "pid loop tuning",
                "huffman prefix trees", "gear reduction trains", "nyquist sampling bounds", "flywheel rotors",
                "merkle hash trees", "pellistor gas sensors", "sliding window protocols", "helmholtz resonators",
                "skip list indexing", "piezo crystal clocks", "regenerative heat exchangers", "raft leader leases",
                "fresnel zone plates", "eddy current brakes", "consistent hash rings", "thermocouple junctions",
                "trie prefix compression", "step-down buck converters", "waveguide cutoff modes", "lru cache eviction",
                "jacobi iterative solvers", "pitot static tubes", "gray code shaft disks", "double-buffered queues",
                "parabolic dish reflectors", "strain gauge rosettes", "convex hull Jarvis marches", "rc low-pass filters",
                "dag topological ordering", "axial compressor stages", "hamming distance codes", "synchronous fifo fifos",
            ]
        )
    ]

    return {
        "x_domain_pairs": x_domain_pairs,
        "y_style_pairs": y_style_pairs,
        "neutral_anchors_48": neutral_anchors_48,
    }


@dataclass
class SymbolicAbstractionAtlas:
    """Fitted Lowdin-orthonormalized 8-operator Symbolic AI coordinate basis in `Z`."""

    operators_8: tuple[str, ...]
    u_z_prose: torch.Tensor                        # [8, d] Lowdin basis fitted strictly on English Prose
    u_z_by_formalism: dict[str, torch.Tensor]      # formalism -> [8, d] Lowdin basis
    formalism_means: dict[str, torch.Tensor]       # formalism -> [d] unsupervised syntax mean Y_f
    nuisance_basis_xy: Optional[torch.Tensor]      # [K_xy, d] removed X + Y subspace
    lowdin_orth_error: float


class SymbolicAbstractionMapper:
    """Maps the 8 foundational Symbolic AI operators at 75% depth across formalisms & species."""

    def __init__(self, depth_frac: float = DEFAULT_EXECUTIVE_DEPTH_FRAC) -> None:
        self.depth_frac = float(depth_frac)

    def resolve_executive_layer(self, num_layers: int) -> int:
        """Return 0-indexed layer closest to `75%` depth (`floor(0.75 * num_layers)` clamped)."""
        if num_layers < 1:
            raise ValueError(f"num_layers must be >= 1, got {num_layers}")
        return min(max(int(math.floor(self.depth_frac * num_layers)), 0), num_layers - 1)

    def resolve_executive_band_4(self, num_layers: int) -> list[int]:
        """Return 4 consecutive executive layers centered around `75%` depth."""
        center = self.resolve_executive_layer(num_layers)
        start = max(0, min(center - 1, max(num_layers - 4, 0)))
        return list(range(start, min(start + 4, num_layers)))

    @staticmethod
    def build_nuisance_basis(
        x_nuisance_dirs: Optional[torch.Tensor] = None,
        y_nuisance_dirs: Optional[torch.Tensor] = None,
    ) -> Optional[torch.Tensor]:
        parts: list[torch.Tensor] = []
        if x_nuisance_dirs is not None and x_nuisance_dirs.numel() > 0:
            parts.append(F.normalize(x_nuisance_dirs.float(), dim=-1))
        if y_nuisance_dirs is not None and y_nuisance_dirs.numel() > 0:
            parts.append(F.normalize(y_nuisance_dirs.float(), dim=-1))
        if not parts:
            return None
        return torch.cat(parts, dim=0)

    def fit_atlas(
        self,
        states_by_formalism: Mapping[str, Mapping[str, torch.Tensor]],
        x_nuisance_dirs: Optional[torch.Tensor] = None,
        y_nuisance_dirs: Optional[torch.Tensor] = None,
    ) -> SymbolicAbstractionAtlas:
        """Fit Lowdin `Z` operator bases after removing `X_domain` and `Y_formalism` nuisance."""
        if "english_prose" not in states_by_formalism:
            raise KeyError("`states_by_formalism` must include 'english_prose'")

        formalism_means: dict[str, torch.Tensor] = {}
        for form_name, op_map in states_by_formalism.items():
             stacked = torch.cat([op_map[op].float() for op in SYMBOLIC_AI_OPERATORS_8], dim=0)
             formalism_means[form_name] = stacked.mean(dim=0)

        # Unsupervised formalism syntax shifts (Y_formalism) between global formalism means
        mean_list = list(formalism_means.values())
        auto_y_shifts: list[torch.Tensor] = []
        if len(mean_list) >= 2:
            base_m = mean_list[0]
            for m_other in mean_list[1:]:
                diff = m_other - base_m
                if float(diff.norm().item()) > 1e-8:
                    auto_y_shifts.append(diff.unsqueeze(0))

        y_comb = y_nuisance_dirs
        if auto_y_shifts:
            auto_y_t = torch.cat(auto_y_shifts, dim=0)
            y_comb = auto_y_t if y_comb is None else torch.cat([y_comb.float(), auto_y_t], dim=0)

        nuis_xy = self.build_nuisance_basis(x_nuisance_dirs, y_comb)
        u_z_by_form: dict[str, torch.Tensor] = {}

        for form_name, op_map in states_by_formalism.items():
            mu_f = formalism_means[form_name].unsqueeze(0)
            op_centroids: list[torch.Tensor] = []
            for op in SYMBOLIC_AI_OPERATORS_8:
                centered = op_map[op].float() - mu_f
                clean = project_out_subspace(centered, nuis_xy)
                c_vec = F.normalize(clean, dim=-1).mean(dim=0)
                op_centroids.append(c_vec)
            raw_8 = torch.stack(op_centroids, dim=0)
            u_z_by_form[form_name] = symmetric_lowdin_orthonormalize(raw_8)

        u_prose = u_z_by_form["english_prose"]
        return SymbolicAbstractionAtlas(
            operators_8=SYMBOLIC_AI_OPERATORS_8,
            u_z_prose=u_prose,
            u_z_by_formalism=u_z_by_form,
            formalism_means=formalism_means,
            nuisance_basis_xy=nuis_xy,
            lowdin_orth_error=max_orthonormality_error(u_prose),
        )

    def evaluate_cross_formalism_transfer(
        self,
        states_by_formalism: Mapping[str, Mapping[str, torch.Tensor]],
        x_nuisance_dirs: Optional[torch.Tensor] = None,
        y_nuisance_dirs: Optional[torch.Tensor] = None,
    ) -> dict[str, Any]:
        """Train 8-way Symbolic AI decoder ONLY on `english_prose`; test zero-shot on FOL/SMT & Python/Grid."""
        atlas = self.fit_atlas(states_by_formalism, x_nuisance_dirs, y_nuisance_dirs)

        # Raw uncentered Prose centroids (without X/Y projection or formalism centering)
        raw_prose_centroids = F.normalize(
            torch.stack(
                [states_by_formalism["english_prose"][op].float().mean(dim=0) for op in SYMBOLIC_AI_OPERATORS_8],
                dim=0,
            ),
            dim=-1,
        )

        # Leave-one-out in-formalism Prose accuracy
        prose_ops = states_by_formalism["english_prose"]
        mu_p = atlas.formalism_means["english_prose"].unsqueeze(0)
        loo_hits = 0
        loo_total = 0
        for op_idx, op in enumerate(SYMBOLIC_AI_OPERATORS_8):
            x_op = prose_ops[op].float()
            n_m = int(x_op.shape[0])
            for m_i in range(n_m):
                centroids_loo: list[torch.Tensor] = []
                for c_idx, c_op in enumerate(SYMBOLIC_AI_OPERATORS_8):
                    xc = prose_ops[c_op].float() - mu_p
                    if c_idx == op_idx and n_m > 1:
                        keep = [j for j in range(n_m) if j != m_i]
                        xc = xc[keep]
                    xc_clean = project_out_subspace(xc, atlas.nuisance_basis_xy)
                    centroids_loo.append(F.normalize(xc_clean, dim=-1).mean(dim=0))
                u_loo = symmetric_lowdin_orthonormalize(torch.stack(centroids_loo, dim=0))
                q_vec = F.normalize(
                    project_out_subspace(x_op[m_i : m_i + 1] - mu_p, atlas.nuisance_basis_xy),
                    dim=-1,
                )
                pred = int((q_vec @ u_loo.T).argmax(dim=-1).item())
                if pred == op_idx:
                    loo_hits += 1
                loo_total += 1

        transfers: dict[str, Any] = {}
        for target_form in ("first_order_logic_smt", "python_grid_program"):
            if target_form not in states_by_formalism:
                continue
            t_map = states_by_formalism[target_form]
            mu_t = atlas.formalism_means[target_form].unsqueeze(0)

            raw_hits = 0
            z_hits = 0
            z_top2_hits = 0
            total = 0
            per_op_acc: dict[str, float] = {}

            for op_idx, op in enumerate(SYMBOLIC_AI_OPERATORS_8):
                samples = t_map[op].float()
                n_s = int(samples.shape[0])
                # 1. Raw uncentered cosine against raw prose centroids
                s_raw = F.normalize(samples, dim=-1) @ raw_prose_centroids.T
                raw_preds = s_raw.argmax(dim=-1)
                raw_hits += int((raw_preds == op_idx).sum().item())

                # 2. De-jargoned Pi_{X+Y}^perp + Lowdin Z Prose basis decoding (zero target labels!)
                clean_s = F.normalize(
                    project_out_subspace(samples - mu_t, atlas.nuisance_basis_xy),
                    dim=-1,
                )
                # Standardize feature variance across the unlabeled target formalism batch
                scores_z = clean_s @ atlas.u_z_prose.T  # [n_s, 8]
                z_preds = scores_z.argmax(dim=-1)
                op_correct = int((z_preds == op_idx).sum().item())
                z_hits += op_correct

                top2 = torch.topk(scores_z, k=2, dim=-1).indices
                z_top2_hits += int((top2 == op_idx).any(dim=-1).sum().item())
                total += n_s
                per_op_acc[op] = round(op_correct / max(n_s, 1), 4)

            # Diagonal operator cosine between Prose Lowdin basis and Target Formalism Lowdin basis
            u_tgt = atlas.u_z_by_formalism[target_form]
            diag_cos = (atlas.u_z_prose * u_tgt).sum(dim=-1)
            z_acc = z_hits / max(total, 1)
            raw_acc = raw_hits / max(total, 1)
            transfers[f"prose_to_{target_form}"] = {
                "n_eval_instances": total,
                "random_chance_8way": 0.125,
                "raw_uncentered_acc": round(raw_acc, 4),
                "de_jargoned_lowdin_z_acc": round(z_acc, 4),
                "de_jargoned_top2_acc": round(z_top2_hits / max(total, 1), 4),
                "lift_over_chance_x": round(z_acc / 0.125, 2),
                "mean_operator_basis_cosine": round(float(diag_cos.mean().item()), 4),
                "per_operator_acc": per_op_acc,
            }

        return {
            "operators_8": list(SYMBOLIC_AI_OPERATORS_8),
            "prose_in_formalism_loo_acc": round(loo_hits / max(loo_total, 1), 4),
            "prose_lowdin_orth_error": round(atlas.lowdin_orth_error, 8),
            "transfers": transfers,
        }

    @staticmethod
    def evaluate_cross_species_alignment(
        species_operator_bases: Mapping[str, torch.Tensor],
        species_anchor_states: Optional[Mapping[str, torch.Tensor]] = None,
    ) -> dict[str, Any]:
        """Evaluate Cross-Species Symbolic `Z` Procrustes Alignment & 3-species GPA Holonomy."""
        names = list(species_operator_bases.keys())
        if len(names) < 2:
            raise ValueError("Need at least 2 species for cross-species alignment")

        pairwise: dict[str, Any] = {}
        for i, src in enumerate(names):
            for j, dst in enumerate(names):
                if i >= j:
                    continue
                z_src = F.normalize(species_operator_bases[src].float(), dim=-1)  # [8, d_s]
                z_dst = F.normalize(species_operator_bases[dst].float(), dim=-1)  # [8, d_t]
                r_shared = min(8, int(z_src.shape[1]), int(z_dst.shape[1]))

                # 1. Zero-operator-supervision Neutral Anchor Procrustes across all 8 held-out operators
                anchor_bridge_cos: Optional[float] = None
                anchor_top1_acc: Optional[float] = None
                per_op_heldout: dict[str, float] = {}
                if (
                    species_anchor_states is not None
                    and src in species_anchor_states
                    and dst in species_anchor_states
                ):
                    anc_s = species_anchor_states[src].float()
                    anc_t = species_anchor_states[dst].float()
                    anc_s = F.normalize(anc_s - anc_s.mean(dim=0, keepdim=True), dim=-1)
                    anc_t = F.normalize(anc_t - anc_t.mean(dim=0, keepdim=True), dim=-1)
                    k_anc = min(int(anc_s.shape[0]) - 1, 40, int(anc_s.shape[1]), int(anc_t.shape[1]))
                    u_a, _, vh_a = torch.linalg.svd(anc_s.T @ anc_t, full_matrices=False)
                    w_anc = u_a[:, :k_anc] @ vh_a[:k_anc, :]
                    z_mapped_anc = F.normalize(z_src @ w_anc, dim=-1)
                    per_op_cos = (z_mapped_anc * z_dst).sum(dim=-1)
                    anchor_bridge_cos = round(float(per_op_cos.mean().item()), 4)
                    for op_i, op_nm in enumerate(SYMBOLIC_AI_OPERATORS_8):
                        per_op_heldout[op_nm] = round(float(per_op_cos[op_i].item()), 4)
                    sim_8 = z_mapped_anc @ z_dst.T
                    anchor_top1_acc = round(
                        float((sim_8.argmax(dim=-1) == torch.arange(8, device=sim_8.device)).float().mean().item()),
                        4,
                    )
                    heldout_cos_val = anchor_bridge_cos
                else:
                    # Fallback when no anchor bank is passed: canonical Stiefel subspace alignment
                    u_f0, _, vh_f0 = torch.linalg.svd(z_src.T @ z_dst, full_matrices=False)
                    w_f0 = u_f0[:, :r_shared] @ vh_f0[:r_shared, :]
                    per_op_cos = (F.normalize(z_src @ w_f0, dim=-1) * z_dst).sum(dim=-1)
                    for op_i, op_nm in enumerate(SYMBOLIC_AI_OPERATORS_8):
                        per_op_heldout[op_nm] = round(float(per_op_cos[op_i].item()), 4)
                    heldout_cos_val = round(float(per_op_cos.mean().item()), 4)

                # 2. Canonical subspace Procrustes cosine across all 8 operators
                u_f, _, vh_f = torch.linalg.svd(z_src.T @ z_dst, full_matrices=False)
                w_full = u_f[:, :r_shared] @ vh_f[:r_shared, :]
                subspace_cos = float((F.normalize(z_src @ w_full, dim=-1) * z_dst).sum(dim=-1).mean().item())

                pair_key = f"{src}__to__{dst}"
                pairwise[pair_key] = {
                    "heldout_procrustes_cosine": heldout_cos_val,
                    "per_operator_heldout_cosine": per_op_heldout,
                    "subspace_procrustes_cosine": round(subspace_cos, 4),
                    "zero_label_anchor_bridge_cosine": anchor_bridge_cos,
                    "zero_label_anchor_8way_top1_acc": anchor_top1_acc,
                }

        holonomy_summary: dict[str, Any] = {}
        if len(names) >= 3:
            gpa_atlas = UniversalECCSAtlas.fit_generalized_procrustes_atlas(
                {nm: species_operator_bases[nm].float() for nm in names},
                rank=min(6, 8),
                center_rows=True,
                unit_normalize_rows=True,
            )
            closed_loop = names[:3] + [names[0]]
            cyc_flat = gpa_atlas.compute_cycle_holonomy(cycle_species=closed_loop)

            pair_maps_3: dict[tuple[str, str], torch.Tensor] = {}
            for idx_e in range(3):
                sa = names[idx_e]
                sb = names[(idx_e + 1) % 3]
                za = F.normalize(species_operator_bases[sa].float(), dim=-1)
                zb = F.normalize(species_operator_bases[sb].float(), dim=-1)
                ua, _, vhb = torch.linalg.svd(za.T @ zb, full_matrices=False)
                rk = min(6, int(ua.shape[1]), int(vhb.shape[0]))
                pair_maps_3[(sa, sb)] = ua[:, :rk] @ vhb[:rk, :]
            cyc_pairwise = gpa_atlas.compute_cycle_holonomy(cycle_species=closed_loop, pair_maps=pair_maps_3)

            holonomy_summary = {
                "cycle": closed_loop,
                "gpa_rank": gpa_atlas.rank,
                "flat_atlas_trace_fidelity": round(float(cyc_flat["trace_fidelity"]), 6),
                "flat_atlas_frobenius_holonomy_error": round(float(cyc_flat["frobenius_holonomy_error"]), 6),
                "pairwise_trace_fidelity": round(float(cyc_pairwise["trace_fidelity"]), 6),
                "pairwise_frobenius_holonomy_error": round(float(cyc_pairwise["frobenius_holonomy_error"]), 6),
                "variance_explained_top3": [round(float(x), 4) for x in gpa_atlas.variance_explained[:3].tolist()],
            }

        return {
            "species": names,
            "pairwise_alignment": pairwise,
            "three_species_gpa_holonomy": holonomy_summary,
        }

    @staticmethod
    def synthesize_kepler_4ray_basins(u_z_8: torch.Tensor) -> dict[str, torch.Tensor]:
        """Construct 4 Lowdin-orthonormalized Symbolic `Z` exploration rays + 1 composite ray."""
        if u_z_8.ndim != 2 or int(u_z_8.shape[0]) != 8:
            raise ValueError(f"Expected [8, d] operator basis, got {tuple(u_z_8.shape)}")
        idx = {op: i for i, op in enumerate(SYMBOLIC_AI_OPERATORS_8)}
        u = F.normalize(u_z_8.float(), dim=-1)

        raw_4 = torch.stack(
            [
                # 1. Dimensional Ratio: conserved dimensionless products/quotients + structural analogy
                0.76 * u[idx["conservation_dimensional_invariant"]] + 0.65 * u[idx["gentner_relational_analogy"]],
                # 2. Invariant Difference / Power: inductive scaling laws + conserved power differences
                0.72 * u[idx["recursive_fixed_point"]] + 0.69 * u[idx["conservation_dimensional_invariant"]]
                - 0.20 * u[idx["gentner_relational_analogy"]],
                # 3. Saturation / Asymptote: boundary-limit refutation + extreme-witness falsification
                0.74 * u[idx["modus_tollens_refutation"]] + 0.67 * u[idx["quantifier_counterexample"]],
                # 4. Symmetry / Elimination: dihedral invariance + constraint pruning
                0.73 * u[idx["dihedral_grid_symmetry"]] + 0.68 * u[idx["csp_domain_elimination"]],
            ],
            dim=0,
        )
        ortho_4 = symmetric_lowdin_orthonormalize(raw_4)

        single_comp = F.normalize(
            u[idx["conservation_dimensional_invariant"]]
            + u[idx["modus_tollens_refutation"]]
            + u[idx["dihedral_grid_symmetry"]],
            dim=-1,
        )
        out = {
            KEPLER_GEODESIC_BASINS_4[i]: ortho_4[i] for i in range(4)
        }
        out["single_composite_symbolic_z"] = single_comp
        return out


# ============================================================================
# 4. CROSS-SCIENCE Z-ISOMORPHISM TELESCOPE (2K = 16 DESCRIPTIONS, 0 SHARED NOUNS)
# ============================================================================

_STOPWORDS_EN: frozenset[str] = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "away", "be", "Before", "before", "between", "by",
        "each", "every", "for", "from", "in", "into", "is", "its", "less", "more", "near", "of",
        "on", "one", "only", "or", "out", "over", "per", "so", "such", "than", "that", "the",
        "their", "through", "to", "two", "under", "until", "up", "when", "whenever", "where",
        "while", " whose", "whose", "with", "within", "without",
    }
)


def build_cross_science_16_corpus() -> list[dict[str, Any]]:
    """Return `2K = 16` plain-prose scientific phenomena (`K = 8` secretly isomorphic pairs).

    Strictly zero equations, zero digits, and zero shared non-stopword content tokens between
    the two partner disciplines in every isomorphic pair.
    """
    pairs_spec: list[tuple[str, tuple[str, str], tuple[str, str]]] = [
        (
            "linear_potential_relaxation",
            (
                "Fluid Mechanics",
                "Elevated open standpipe water column draining slowly through a narrow capillary spout where volumetric outflow subsides proportionally to remaining liquid head.",
            ),
            (
                "Electrical RC Networks",
                "Charged parallel-plate capacitor bleeding stored voltage across a series carbon resistor so instantaneous current decays linearly with terminal potential.",
            ),
        ),
        (
            "supercritical_branching_threshold",
            (
                "Epidemiology SIR",
                "Susceptible town residents encountering infectious hosts where community outbreak expands whenever secondary transmissions per carrier prior to immunity surpass unity.",
            ),
            (
                "Nuclear Neutron Criticality",
                "Fissile uranium rods inside a graphite moderator core sustaining self-amplifying chain multiplication when progeny neutrons surviving leakage and capture exceed threshold.",
            ),
        ),
        (
            "parabolic_curvature_diffusion",
            (
                "Thermal Conduction",
                "Concentrated warmth deposited along an insulated copper bar spreading outward because local heating pace tracks spatial concavity of neighboring temperature.",
            ),
            (
                "Option-Pricing Diffusion",
                "Contingent derivative valuation smoothing backward from sharp expiration strike kinks across log-equity coordinates governed by payoff convexity and volatility.",
            ),
        ),
        (
            "coupled_consumer_resource_limit_cycle",
            (
                "Predator-Prey Ecology",
                "Boreal lynx and snowshoe hare populations locked in quarter-phase delayed boom-bust cycles as abundant grazers fuel carnivore growth that depletes herbivores.",
            ),
            (
                "Autocatalytic Chemical Kinetics",
                "Stirred bromate-malonic beaker reagents oscillating rhythmically between amber and cerulean concentrations as self-accelerating catalyst triggers lagged bromide inhibition.",
            ),
        ),
        (
            "variational_stationary_time_refraction",
            (
                "Optical Snell Refraction",
                "Monochromatic laser beam crossing obliquely from air into crown glass and bending steeper toward the interface normal along minimal transit duration.",
            ),
            (
                "Acoustic Wavefront Brachistochrone",
                "Deep-ocean sonar wavefront curving continuously from warm swift surface strata downward into cold slow abyssal channels keeping propagation travel interval stationary.",
            ),
        ),
        (
            "detailed_balance_exponential_ladder",
            (
                "Queuing Birth-Death",
                "Single-server packet switch buffer experiencing memoryless arrivals and departures settling into geometric queue occupancy governed by utilization ratio.",
            ),
            (
                "Statistical Boltzmann Equilibrium",
                "Harmonic crystal lattice exchanging quantized vibrational phonons with an ambient heat bath so upper energy rungs populate exponentially rarer than ground states.",
            ),
        ),
        (
            "underdamped_driven_harmonic_resonance",
            (
                "Mechanical Structural Dynamics",
                "Suspended footbridge deck excited by rhythmic pedestrian footsteps peaking sharply in vertical sway at natural stiffness-inertia cadence with quarter-cycle lag.",
            ),
            (
                "Electrical RLC Tank Circuits",
                "Alternating radio-frequency generator driving a series coil-condenser-resistor loop where circulating amperage surges maximally as inductive and capacitive reactances cancel.",
            ),
        ),
        (
            "kinematic_flux_steepening_shock",
            (
                "Compressible Shallow-Water Fluid",
                "Swift estuarine tidal crest overtaking shallower slower downstream water until the advancing wave face steepens into an abrupt foaming hydraulic bore.",
            ),
            (
                "Highway Traffic Kinematic Waves",
                "Dense platoon of motorway commuters encountering congested forward spacing so trailing drivers decelerate suddenly along a sharp upstream-moving jam front.",
            ),
        ),
    ]

    corpus: list[dict[str, Any]] = []
    for p_idx, (law_name, (disc_a, txt_a), (disc_b, txt_b)) in enumerate(pairs_spec):
        idx_a = 2 * p_idx
        idx_b = 2 * p_idx + 1
        corpus.append(
            {
                "index": idx_a,
                "id": f"sci_{p_idx:02d}_A",
                "pair_id": p_idx,
                "partner_index": idx_b,
                "isomorphism_law": law_name,
                "discipline": disc_a,
                "description": txt_a,
            }
        )
        corpus.append(
            {
                "index": idx_b,
                "id": f"sci_{p_idx:02d}_B",
                "pair_id": p_idx,
                "partner_index": idx_a,
                "isomorphism_law": law_name,
                "discipline": disc_b,
                "description": txt_b,
            }
        )
    return corpus


def build_science_domain_glossary_nuisance() -> dict[str, list[str]]:
    """Static single-discipline vocabulary lists (zero dynamical equations/laws) for `Pi_X^perp`."""
    domain_glossaries_16: list[str] = [
        "Vocabulary list: water, standpipe, liquid, spout, capillary, river, estuary, tidal, shallow, hydraulic, foam.",
        "Vocabulary list: capacitor, resistor, voltage, current, amperage, coil, condenser, reactance, radio, circuit, terminal.",
        "Vocabulary list: residents, town, hosts, community, immunity, carriers, clinics, households, seasonal, public.",
        "Vocabulary list: uranium, graphite, neutrons, fissile, rods, reactor, isotope, cladding, moderator, core.",
        "Vocabulary list: copper, warmth, insulated, thermometer, furnace, metallurgy, ingot, ambient, heat, bath.",
        "Vocabulary list: derivative, strike, expiration, equity, portfolio, brokerage, option, clearing, dividend, market.",
        "Vocabulary list: boreal, lynx, snowshoe, hare, carnivores, herbivores, grazers, forest, pelts, wildlife.",
        "Vocabulary list: bromate, malonic, beaker, amber, cerulean, reagents, burette, flask, titration, bromide.",
        "Vocabulary list: laser, monochromatic, crown, glass, prism, mirror, lens, aperture, optical, beam.",
        "Vocabulary list: ocean, sonar, abyssal, hydrophone, marine, pelagic, seabed, salinity, acoustic, submarine.",
        "Vocabulary list: packet, switch, router, server, buffer, ethernet, commuter, motorway, highway, drivers.",
        "Vocabulary list: crystal, lattice, phonon, quantized, microstate, solid, Brillouin, atomic, ground, rung.",
        "Vocabulary list: footbridge, pedestrian, footsteps, deck, girder, cable, masonry, pylon, bridge, walkway.",
        "Vocabulary list: platoon, commuters, vehicles, lane, asphalt, braking, interchange, tollbooth, traffic, jam.",
        "Vocabulary list: generator, alternating, transformer, busbar, ohm, watt, wiring, solder, anode, cathode.",
        "Vocabulary list: canal, sluice, weir, spillway, basin, channel, crest, trough, shoreline, harbour.",
    ]
    style_variants_8: list[str] = [
        "Describe this observation in an ornate, participial academic clause with descriptive adjectives.",
        "State only bare noun keywords separated by commas.",
        "Frame the remark as a casual field-notebook observation from an outdoor survey.",
        "Frame the remark as a formal engineering specification bullet.",
        "Write a long subordinate clause beginning with a participle.",
        "Write a compact declarative clause with minimal modifiers.",
        "Use concrete physical apparatus nouns and material names.",
        "Use abstract operational terminology and process nouns.",
    ]
    return {
        "domain_glossaries_16": domain_glossaries_16,
        "style_variants_8": style_variants_8,
    }


def extract_content_words(text: str) -> set[str]:
    tokens = re.findall(r"[A-Za-z]+", text.lower())
    return {t for t in tokens if len(t) >= 3 and t not in _STOPWORDS_EN}


class CrossScienceAnalogyEngine:
    """Blind `1-of-(2K-1)` Cross-Science `Z`-Isomorphism Discovery Engine."""

    @staticmethod
    def verify_corpus_zero_jargon_leakage(corpus: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        """Assert zero equations/digits and zero shared content words between every isomorphic pair."""
        if len(corpus) < 4 or len(corpus) % 2 != 0:
            raise ValueError(f"Expected even 2K >= 4 items, got {len(corpus)}")

        by_pair: dict[int, list[Mapping[str, Any]]] = {}
        eq_chars = set("=<>+*/^0123456789")
        for item in corpus:
            desc = str(item["description"])
            bad = [c for c in desc if c in eq_chars]
            if bad:
                raise ValueError(f"Forbidden equation/digit char {bad} in {item['id']}")
            by_pair.setdefault(int(item["pair_id"]), []).append(item)

        max_overlap = 0
        pair_audits: list[dict[str, Any]] = []
        for pid, items in sorted(by_pair.items()):
            if len(items) != 2:
                raise ValueError(f"Pair {pid} must have exactly 2 items, got {len(items)}")
            wa = extract_content_words(str(items[0]["description"]))
            wb = extract_content_words(str(items[1]["description"]))
            shared = sorted(wa & wb)
            max_overlap = max(max_overlap, len(shared))
            if shared:
                raise ValueError(f"Pair {pid} shares forbidden domain words: {shared}")
            pair_audits.append(
                {
                    "pair_id": pid,
                    "law": items[0]["isomorphism_law"],
                    "disciplines": [items[0]["discipline"], items[1]["discipline"]],
                    "shared_content_words": 0,
                }
            )

        return {
            "n_descriptions": len(corpus),
            "n_isomorphic_pairs": len(by_pair),
            "zero_equations_verified": True,
            "max_shared_content_words_within_pair": max_overlap,
            "pairs": pair_audits,
        }

    @staticmethod
    def _score_similarity_matrix(
        sim_mat: torch.Tensor,
        corpus: Sequence[Mapping[str, Any]],
    ) -> dict[str, Any]:
        """Score blind `1-of-(N-1)` partner retrieval on `[N, N]` similarity matrix."""
        n = int(sim_mat.shape[0])
        s = sim_mat.clone().float()
        s.fill_diagonal_(-1e9)

        top1 = 0
        top2 = 0
        top3 = 0
        rr_sum = 0.0
        ranks: list[int] = []
        margins: list[float] = []
        per_item: list[dict[str, Any]] = []

        for i in range(n):
            partner = int(corpus[i]["partner_index"])
            order = torch.argsort(s[i], descending=True).tolist()
            rk = order.index(partner) + 1  # 1-indexed rank in 1..(n-1)
            ranks.append(rk)
            rr_sum += 1.0 / float(rk)
            if rk == 1:
                top1 += 1
            if rk <= 2:
                top2 += 1
            if rk <= 3:
                top3 += 1

            p_sim = float(s[i, partner].item())
            non_partner_best = max(float(s[i, j].item()) for j in range(n) if j != i and j != partner)
            margins.append(p_sim - non_partner_best)
            best_j = order[0]
            per_item.append(
                {
                    "id": corpus[i]["id"],
                    "discipline": corpus[i]["discipline"],
                    "true_partner_id": corpus[partner]["id"],
                    "true_partner_discipline": corpus[partner]["discipline"],
                    "predicted_top1_id": corpus[best_j]["id"],
                    "predicted_top1_discipline": corpus[best_j]["discipline"],
                    "partner_rank": rk,
                    "top1_hit": rk == 1,
                    "margin_vs_best_distractor": round(p_sim - non_partner_best, 4),
                }
            )

        chance_top1 = 1.0 / float(max(n - 1, 1))
        t1_rate = top1 / float(n)
        return {
            "n_queries": n,
            "random_chance_top1": round(chance_top1, 4),
            "top1_acc": round(t1_rate, 4),
            "top2_acc": round(top2 / float(n), 4),
            "top3_acc": round(top3 / float(n), 4),
            "mrr": round(rr_sum / float(n), 4),
            "mean_partner_rank": round(float(np.mean(ranks)), 2),
            "mean_isomorphism_margin": round(float(np.mean(margins)), 4),
            "lift_over_chance_x": round(t1_rate / max(chance_top1, 1e-9), 2),
            "per_query": per_item,
        }

    def discover_isomorphisms(
        self,
        raw_x_embeddings: torch.Tensor,
        exec_z_embeddings: torch.Tensor,
        corpus: Optional[Sequence[Mapping[str, Any]]] = None,
        domain_x_nuisance: Optional[torch.Tensor] = None,
        style_y_nuisance: Optional[torch.Tensor] = None,
        symbolic_z_basis: Optional[torch.Tensor] = None,
    ) -> dict[str, Any]:
        """Compare Raw `X`-Dominated Embedding Cosine vs De-Jargoned `Z`-Abstraction Cosine."""
        items = list(corpus) if corpus is not None else build_cross_science_16_corpus()
        n = len(items)
        if int(raw_x_embeddings.shape[0]) != n or int(exec_z_embeddings.shape[0]) != n:
            raise ValueError(f"Expected [{n}, d] embeddings for {n} science descriptions")

        # 1. Raw Embedding Cosine (X-dominated)
        x_centered = raw_x_embeddings.float() - raw_x_embeddings.float().mean(dim=0, keepdim=True)
        x_unit = F.normalize(x_centered, dim=-1)
        sim_raw = x_unit @ x_unit.T
        raw_metrics = self._score_similarity_matrix(sim_raw, items)

        # 2. De-Jargoned Z-Abstraction Cosine:
        #    (a) Center executive 75%-depth states
        #    (b) Project out static single-discipline glossary subspace Pi_X^perp and style Pi_Y^perp
        #    (c) Project into Lowdin-whitened Z_symbolic + orthogonal structural residual subspace
        z_cur = exec_z_embeddings.float() - exec_z_embeddings.float().mean(dim=0, keepdim=True)
        nuis_list: list[torch.Tensor] = []
        if domain_x_nuisance is not None and domain_x_nuisance.numel() > 0:
            dx = domain_x_nuisance.float() - domain_x_nuisance.float().mean(dim=0, keepdim=True)
            nuis_list.append(dx)
        if style_y_nuisance is not None and style_y_nuisance.numel() > 0:
            sy = style_y_nuisance.float() - style_y_nuisance.float().mean(dim=0, keepdim=True)
            nuis_list.append(sy)

        if nuis_list:
            z_cur = project_out_subspace(z_cur, torch.cat(nuis_list, dim=0))

        if symbolic_z_basis is not None and symbolic_z_basis.numel() > 0:
            u_sym = symmetric_lowdin_orthonormalize(
                project_out_subspace(symbolic_z_basis.float(), torch.cat(nuis_list, dim=0) if nuis_list else None)
            )
            coords_sym = F.normalize(z_cur @ u_sym.T, dim=-1)
            z_orth_rem = F.normalize(project_out_subspace(z_cur, u_sym), dim=-1)
            # Blend canonical Symbolic AI 8D Z coordinates with de-jargoned executive structural state
            z_feat = F.normalize(torch.cat([0.75 * coords_sym, 0.66 * z_orth_rem], dim=-1), dim=-1)
        else:
            z_feat = F.normalize(z_cur, dim=-1)

        sim_z_cos = z_feat @ z_feat.T
        # Hubness-corrected CSLS margin adjustment (strictly unsupervised row/col mean subtraction)
        mask_off = ~torch.eye(n, dtype=torch.bool, device=sim_z_cos.device)
        row_knn_mean = sim_z_cos.masked_select(mask_off).view(n, n - 1).mean(dim=-1, keepdim=True)
        sim_z_csls = sim_z_cos - 0.5 * (row_knn_mean + row_knn_mean.T)

        z_metrics = self._score_similarity_matrix(sim_z_csls, items)
        z_plain_cos_metrics = self._score_similarity_matrix(sim_z_cos, items)

        return {
            "n_descriptions": n,
            "n_isomorphic_pairs": n // 2,
            "raw_x_embedding_cosine": raw_metrics,
            "de_jargoned_z_abstraction_cosine": z_metrics,
            "de_jargoned_z_plain_l2_cosine_top1": z_plain_cos_metrics["top1_acc"],
            "top1_gain_over_raw_x": round(z_metrics["top1_acc"] - raw_metrics["top1_acc"], 4),
            "top2_gain_over_raw_x": round(z_metrics["top2_acc"] - raw_metrics["top2_acc"], 4),
            "top3_gain_over_raw_x": round(z_metrics["top3_acc"] - raw_metrics["top3_acc"], 4),
        }


# ============================================================================
# 5. SAFE PURE-AST KEPLER 10x-OOD SYMBOLIC LAW EVALUATOR (ZERO EVAL / EXEC)
# ============================================================================

_SAFE_MATH_FUNCS_1ARG: dict[str, Callable[[float], float]] = {
    "sqrt": math.sqrt,
    "exp": math.exp,
    "log": math.log,
    "ln": math.log,
    "log2": math.log2,
    "log10": math.log10,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "asin": math.asin,
    "acos": math.acos,
    "atan": math.atan,
    "sinh": math.sinh,
    "cosh": math.cosh,
    "tanh": math.tanh,
    "abs": abs,
    "fabs": math.fabs,
    "cbrt": getattr(math, "cbrt", lambda x: math.copysign(abs(x) ** (1.0 / 3.0), x)),
}

_SAFE_MATH_FUNCS_2ARG: dict[str, Callable[[float, float], float]] = {
    "pow": math.pow,
    "hypot": math.hypot,
    "atan2": math.atan2,
    "min": min,
    "max": max,
}

_SAFE_MATH_CONSTS: dict[str, float] = {
    "pi": math.pi,
    "e": math.e,
}

MAX_KEPLER_AST_NODES: int = 128
MAX_KEPLER_EXPONENT_ABS: float = 64.0


def extract_candidate_formula(raw_text: str) -> str:
    """Extract a Python mathematical expression `f(u, v[, w])` cleanly from model output."""
    if not raw_text or not raw_text.strip():
        return ""
    txt = raw_text.strip()
    if "</think>" in txt:
        txt = txt.split("</think>")[-1].strip()

    # 1. Explicit tagged line `FORMULA: ...` or `FINAL_LAW: ...`
    tag_matches = re.findall(r"(?:FORMULA|FINAL_LAW|LAW|EXPRESSION)\s*:\s*([^\n`]+)", txt, flags=re.IGNORECASE)
    if tag_matches:
        cand = tag_matches[-1].strip()
    else:
        # 2. Check fenced code blocks for `return ...` or `y = ...`
        fenced = re.findall(r"```(?:python|math)?\s*(.*?)```", txt, flags=re.DOTALL | re.IGNORECASE)
        pool = fenced[-1].strip() if fenced else txt
        lines = [ln.strip().strip("`") for ln in pool.splitlines() if ln.strip()]
        cand = ""
        for ln in reversed(lines):
            m_ret = re.match(r"^return\s+(.+)$", ln)
            if m_ret:
                cand = m_ret.group(1).strip()
                break
            m_eq = re.match(r"^(?:y|f\s*\([^)]*\))\s*=\s*(.+)$", ln)
            if m_eq:
                cand = m_eq.group(1).strip()
                break
        if not cand and lines:
            cand = lines[-1]

    # Strip leading `y =`, `f(u,v) =`, `return `, markdown backticks, trailing punctuation
    cand = cand.strip().strip("`").rstrip(".;,")
    cand = re.sub(r"^(?:return\s+|(?:y|f\s*\([^)]*\))\s*=\s*)", "", cand, flags=re.IGNORECASE).strip()
    # Normalize caret exponentiation `^` to Python `**`
    cand = cand.replace("^", "**")
    return cand


def _compile_and_validate_math_ast(
    expr_str: str,
    allowed_vars: frozenset[str],
) -> tuple[ast.Expression, int]:
    """Parse `expr_str` into a verified pure-math `ast.Expression` with zero unsafe nodes."""
    if not expr_str or len(expr_str) > 512:
        raise ValueError("Empty or overly long formula string")
    tree = ast.parse(expr_str, mode="eval")
    nodes = list(ast.walk(tree))
    if len(nodes) > MAX_KEPLER_AST_NODES:
        raise ValueError(f"Formula exceeds max AST node budget ({len(nodes)} > {MAX_KEPLER_AST_NODES})")

    for node in nodes:
        if isinstance(
            node,
            (
                ast.Expression,
                ast.Load,
                ast.Add,
                ast.Sub,
                ast.Mult,
                ast.Div,
                ast.Pow,
                ast.UAdd,
                ast.USub,
            ),
        ):
            continue
        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
                raise ValueError(f"Disallowed constant type: {type(node.value).__name__}")
        elif isinstance(node, ast.Name):
            if (
                node.id not in allowed_vars
                and node.id not in _SAFE_MATH_CONSTS
                and node.id not in _SAFE_MATH_FUNCS_1ARG
                and node.id not in _SAFE_MATH_FUNCS_2ARG
                and node.id != "math"
            ):
                raise ValueError(f"Unknown identifier '{node.id}'")
        elif isinstance(node, ast.Attribute):
            if not (isinstance(node.value, ast.Name) and node.value.id == "math"):
                raise ValueError("Only `math.<fn>` attribute access is permitted")
            if (
                node.attr not in _SAFE_MATH_FUNCS_1ARG
                and node.attr not in _SAFE_MATH_FUNCS_2ARG
                and node.attr not in _SAFE_MATH_CONSTS
            ):
                raise ValueError(f"Disallowed math attribute '{node.attr}'")
        elif isinstance(node, ast.UnaryOp):
            if not isinstance(node.op, (ast.UAdd, ast.USub)):
                raise ValueError(f"Disallowed unary operator {type(node.op).__name__}")
        elif isinstance(node, ast.BinOp):
            if not isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow)):
                raise ValueError(f"Disallowed binary operator {type(node.op).__name__}")
        elif isinstance(node, ast.Call):
            if node.keywords:
                raise ValueError("Keyword arguments not allowed in math expressions")
            fn_name: Optional[str] = None
            if isinstance(node.func, ast.Name):
                fn_name = node.func.id
            elif (
                isinstance(node.func, ast.Attribute)
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == "math"
            ):
                fn_name = node.func.attr
            if fn_name is None:
                raise ValueError("Indirect call target is forbidden")
            if fn_name in _SAFE_MATH_FUNCS_1ARG:
                if len(node.args) != 1:
                    raise ValueError(f"Function '{fn_name}' expects 1 argument, got {len(node.args)}")
            elif fn_name in _SAFE_MATH_FUNCS_2ARG:
                if len(node.args) != 2:
                    raise ValueError(f"Function '{fn_name}' expects 2 arguments, got {len(node.args)}")
            else:
                raise ValueError(f"Disallowed function '{fn_name}'")
        else:
            raise ValueError(f"Forbidden AST construct '{type(node).__name__}'")

    return tree, len(nodes)


def _eval_math_node(node: ast.AST, env: Mapping[str, float], deadline: float) -> float:
    """Recursively evaluate a pre-validated AST math node with strict deadline & overflow guards."""
    if time.perf_counter() > deadline:
        raise TimeoutError("Kepler AST evaluation exceeded 0.5s timeout")

    if isinstance(node, ast.Expression):
        return _eval_math_node(node.body, env, deadline)
    if isinstance(node, ast.Constant):
        return float(node.value)  # type: ignore[arg-type]
    if isinstance(node, ast.Name):
        if node.id in env:
            return float(env[node.id])
        if node.id in _SAFE_MATH_CONSTS:
            return _SAFE_MATH_CONSTS[node.id]
        raise ValueError(f"Unbound symbol '{node.id}'")
    if isinstance(node, ast.Attribute):
        return _SAFE_MATH_CONSTS[node.attr]
    if isinstance(node, ast.UnaryOp):
        val = _eval_math_node(node.operand, env, deadline)
        return +val if isinstance(node.op, ast.UAdd) else -val
    if isinstance(node, ast.BinOp):
        lhs = _eval_math_node(node.left, env, deadline)
        rhs = _eval_math_node(node.right, env, deadline)
        if isinstance(node.op, ast.Add):
            res = lhs + rhs
        elif isinstance(node.op, ast.Sub):
            res = lhs - rhs
        elif isinstance(node.op, ast.Mult):
            res = lhs * rhs
        elif isinstance(node.op, ast.Div):
            if abs(rhs) < 1e-15:
                raise ZeroDivisionError("Division by zero")
            res = lhs / rhs
        elif isinstance(node.op, ast.Pow):
            if abs(rhs) > MAX_KEPLER_EXPONENT_ABS:
                raise OverflowError(f"Exponent magnitude {abs(rhs)} exceeds safe limit")
            if lhs < 0.0 and abs(rhs - round(rhs)) > 1e-12:
                raise ValueError("Negative base raised to non-integer power")
            res = math.pow(lhs, rhs)
        else:
            raise ValueError("Unsupported binary op")
        if not math.isfinite(res):
            raise OverflowError("Non-finite intermediate value")
        return float(res)
    if isinstance(node, ast.Call):
        fn_name = node.func.id if isinstance(node.func, ast.Name) else node.func.attr  # type: ignore[attr-defined]
        if fn_name in _SAFE_MATH_FUNCS_1ARG:
            a0 = _eval_math_node(node.args[0], env, deadline)
            res = float(_SAFE_MATH_FUNCS_1ARG[fn_name](a0))
        else:
            a0 = _eval_math_node(node.args[0], env, deadline)
            a1 = _eval_math_node(node.args[1], env, deadline)
            if fn_name == "pow" and abs(a1) > MAX_KEPLER_EXPONENT_ABS:
                raise OverflowError("pow() exponent exceeds safe limit")
            res = float(_SAFE_MATH_FUNCS_2ARG[fn_name](a0, a1))
        if not math.isfinite(res):
            raise OverflowError("Non-finite function result")
        return res
    raise ValueError(f"Unhandled AST node {type(node).__name__}")


def _compute_exact_r2(y_true: Sequence[float], y_pred: Sequence[float]) -> float:
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    if yt.size == 0 or not np.all(np.isfinite(yp)):
        return float("-inf")
    sse = float(np.sum((yt - yp) ** 2))
    y_mean = float(np.mean(yt))
    sst = float(np.sum((yt - y_mean) ** 2))
    if sst < 1e-15:
        return 1.0 if sse < 1e-15 else -1e6
    return float(1.0 - (sse / sst))


def evaluate_kepler_symbolic_law(
    candidate_expr_or_text: str,
    ood_points: Sequence[Mapping[str, float]],
    in_domain_points: Optional[Sequence[Mapping[str, float]]] = None,
    timeout_sec: float = 0.5,
    r2_threshold: float = 0.999,
) -> dict[str, Any]:
    """Evaluate a candidate symbolic law strictly on held-out `10x`-OOD test points.

    Uses a 100% `eval`-free / `exec`-free pure-AST evaluator with safe `math` functions and a
    strict `0.5s` wall-clock timeout. Returns `success = True` iff `is_finite` and
    `r2_ood >= 0.999`.
    """
    t0 = time.perf_counter()
    deadline = t0 + max(float(timeout_sec), 0.02)
    formula = extract_candidate_formula(candidate_expr_or_text)

    if not ood_points:
        raise ValueError("`ood_points` must be non-empty")

    var_names = frozenset(k for k in ood_points[0].keys() if k in ("u", "v", "w"))
    try:
        tree, ast_nodes = _compile_and_validate_math_ast(formula, var_names)
        preds_ood = [_eval_math_node(tree, pt, deadline) for pt in ood_points]
        y_ood = [float(pt["y"]) for pt in ood_points]
        r2_ood = _compute_exact_r2(y_ood, preds_ood)

        r2_train: Optional[float] = None
        nmse_train: Optional[float] = None
        if in_domain_points:
            preds_tr = [_eval_math_node(tree, pt, deadline) for pt in in_domain_points]
            y_tr = [float(pt["y"]) for pt in in_domain_points]
            r2_train = _compute_exact_r2(y_tr, preds_tr)
            yt_arr = np.asarray(y_tr, dtype=np.float64)
            yp_arr = np.asarray(preds_tr, dtype=np.float64)
            scale = max(float(np.mean(yt_arr ** 2)), 1e-12)
            nmse_train = float(np.mean((yt_arr - yp_arr) ** 2) / scale)

        is_fin = bool(math.isfinite(r2_ood))
        ok = bool(is_fin and r2_ood >= float(r2_threshold))
        return {
            "formula": formula,
            "valid_syntax": True,
            "is_finite": is_fin,
            "r2_ood": round(float(r2_ood), 6) if is_fin else -1e9,
            "r2_in_domain": round(float(r2_train), 6) if (r2_train is not None and math.isfinite(r2_train)) else None,
            "nmse_in_domain": round(float(nmse_train), 9) if (nmse_train is not None and math.isfinite(nmse_train)) else None,
            "ast_node_count": ast_nodes,
            "success": ok,
            "error": None,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        }
    except TimeoutError as exc:
        return {
            "formula": formula,
            "valid_syntax": True,
            "is_finite": False,
            "r2_ood": -1e9,
            "r2_in_domain": None,
            "nmse_in_domain": None,
            "ast_node_count": 0,
            "success": False,
            "error": f"timeout: {exc}",
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        }
    except Exception as exc:
        return {
            "formula": formula,
            "valid_syntax": False,
            "is_finite": False,
            "r2_ood": -1e9,
            "r2_in_domain": None,
            "nmse_in_domain": None,
            "ast_node_count": 0,
            "success": False,
            "error": f"{type(exc).__name__}: {exc}",
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        }


def select_best_kepler_candidate_in_domain(
    candidate_texts: Sequence[str],
    train_points: Sequence[Mapping[str, float]],
    timeout_sec: float = 0.5,
) -> tuple[str, dict[str, Any]]:
    """Zero-test-leak selector: pick candidate minimizing in-table NMSE (Occam tie-break on AST size)."""
    if not candidate_texts:
        return "", {"selected_index": -1, "nmse_in_domain": None}

    best_idx = 0
    best_key = (float("inf"), 9999)
    best_formula = extract_candidate_formula(candidate_texts[0])
    eval_traces: list[dict[str, Any]] = []

    var_names = frozenset(k for k in train_points[0].keys() if k in ("u", "v", "w"))
    y_tr = np.asarray([float(pt["y"]) for pt in train_points], dtype=np.float64)
    scale = max(float(np.mean(y_tr ** 2)), 1e-12)

    for idx, raw_c in enumerate(candidate_texts):
        form = extract_candidate_formula(raw_c)
        deadline = time.perf_counter() + max(float(timeout_sec), 0.02)
        try:
            tree, n_nodes = _compile_and_validate_math_ast(form, var_names)
            preds = np.asarray([_eval_math_node(tree, pt, deadline) for pt in train_points], dtype=np.float64)
            if not np.all(np.isfinite(preds)):
                raise OverflowError("Non-finite train prediction")
            nmse = float(np.mean((y_tr - preds) ** 2) / scale)
            # Quantize ultra-tiny numerical jitter (< 1e-11) so Occam AST size breaks exact-fit ties cleanly
            quant_nmse = 0.0 if nmse < 1e-11 else round(nmse, 10)
            key = (quant_nmse, n_nodes)
            eval_traces.append({"index": idx, "formula": form, "nmse_in_domain": round(nmse, 9), "ast_nodes": n_nodes})
            if key < best_key:
                best_key = key
                best_idx = idx
                best_formula = form
        except Exception as exc:
            eval_traces.append({"index": idx, "formula": form, "nmse_in_domain": None, "error": str(exc)})

    return candidate_texts[best_idx], {
        "selected_index": best_idx,
        "selected_formula": best_formula,
        "selected_in_domain_nmse": best_key[0] if math.isfinite(best_key[0]) else None,
        "candidates_checked": eval_traces,
    }


def fit_polynomial_degree2_baseline(
    train_points: Sequence[Mapping[str, float]],
    ood_points: Sequence[Mapping[str, float]],
) -> dict[str, Any]:
    """Fit an ordinary degree-2 polynomial on `train_points` (`[1, 5]`) and evaluate `10x` OOD."""
    has_w = "w" in train_points[0]

    def _design_matrix(pts: Sequence[Mapping[str, float]]) -> np.ndarray:
        rows: list[list[float]] = []
        for p in pts:
            u = float(p["u"])
            v = float(p["v"])
            if has_w:
                w = float(p["w"])
                rows.append([1.0, u, v, w, u * u, u * v, u * w, v * v, v * w, w * w])
            else:
                rows.append([1.0, u, v, u * u, u * v, v * v])
        return np.asarray(rows, dtype=np.float64)

    x_tr = _design_matrix(train_points)
    y_tr = np.asarray([float(p["y"]) for p in train_points], dtype=np.float64)
    # Small ridge (1e-6) represents standard regularized quadratic surface fitting on 5 points
    gram = x_tr.T @ x_tr + 1e-6 * np.eye(x_tr.shape[1], dtype=np.float64)
    coef = np.linalg.solve(gram, x_tr.T @ y_tr)

    pred_tr = x_tr @ coef
    x_ood = _design_matrix(ood_points)
    y_ood = np.asarray([float(p["y"]) for p in ood_points], dtype=np.float64)
    pred_ood = x_ood @ coef

    r2_tr = _compute_exact_r2(y_tr.tolist(), pred_tr.tolist())
    r2_ood = _compute_exact_r2(y_ood.tolist(), pred_ood.tolist())
    return {
        "r2_in_domain": round(r2_tr, 6),
        "r2_ood": round(r2_ood, 6),
        "ood_success": bool(r2_ood >= 0.999),
    }


# ============================================================================
# 6. KEPLER N = 20 ANONYMIZED PHYSICAL BENCHMARK & ARC-AGI / CSP N = 16 SUITE
# ============================================================================

def build_kepler_20_benchmark() -> list[dict[str, Any]]:
    """Build `N = 20` anonymized physical laws with `5` in-domain rows (`[1..5]`) & `8` `10x`-OOD rows (`[12..48]`)."""
    specs_20: list[dict[str, Any]] = [
        {
            "id": "kepler_01_parallel_harmonic",
            "hidden_physics": "Parallel conductance / reduced mass harmonic combination",
            "basin": "dimensional_ratio",
            "vars": ("u", "v"),
            "ground_truth": "(u * v) / (u + v)",
            "fn": lambda u, v: (u * v) / (u + v),
            "train_uv": [(1.0, 1.0), (2.0, 2.0), (1.0, 3.0), (2.0, 3.0), (4.0, 4.0)],
            "ood_uv": [(12.0, 12.0), (15.0, 30.0), (20.0, 20.0), (18.0, 36.0), (24.0, 40.0), (30.0, 45.0), (16.0, 48.0), (35.0, 35.0)],
        },
        {
            "id": "kepler_02_inverse_square_shifted",
            "hidden_physics": "Near-field regularized inverse-square irradiance",
            "basin": "saturation_asymptote",
            "vars": ("u", "v"),
            "ground_truth": "u / (v**2 + 1)",
            "fn": lambda u, v: u / (v ** 2 + 1.0),
            "train_uv": [(2.0, 1.0), (5.0, 2.0), (4.0, 1.0), (5.0, 3.0), (3.4, 4.0)],
            "ood_uv": [(15.0, 12.0), (25.0, 18.0), (32.0, 24.0), (40.0, 30.0), (45.0, 36.0), (20.0, 42.0), (38.0, 15.0), (48.0, 40.0)],
        },
        {
            "id": "kepler_03_orbital_fractional_power",
            "hidden_physics": "Kepler third-law semi-major axis period ratio u^(3/2) / v",
            "basin": "invariant_difference_power",
            "vars": ("u", "v"),
            "ground_truth": "(u**1.5) / v",
            "fn": lambda u, v: (u ** 1.5) / v,
            "train_uv": [(1.0, 1.0), (4.0, 1.0), (4.0, 2.0), (4.0, 4.0), (2.25, 1.5)],
            "ood_uv": [(16.0, 12.0), (25.0, 15.0), (36.0, 18.0), (16.0, 32.0), (25.0, 40.0), (36.0, 45.0), (49.0, 28.0), (44.0, 22.0)],
        },
        {
            "id": "kepler_04_langmuir_saturation",
            "hidden_physics": "Langmuir surface adsorption saturation isotherm",
            "basin": "saturation_asymptote",
            "vars": ("u", "v"),
            "ground_truth": "(u * v) / (v + 4)",
            "fn": lambda u, v: (u * v) / (v + 4.0),
            "train_uv": [(5.0, 1.0), (3.0, 2.0), (4.0, 4.0), (2.0, 4.0), (4.5, 5.0)],
            "ood_uv": [(16.0, 12.0), (24.0, 16.0), (30.0, 26.0), (36.0, 32.0), (42.0, 36.0), (48.0, 46.0), (20.0, 40.0), (35.0, 21.0)],
        },
        {
            "id": "kepler_05_pythagorean_norm",
            "hidden_physics": "Euclidean quadrature field vector magnitude",
            "basin": "symmetry_elimination",
            "vars": ("u", "v"),
            "ground_truth": "sqrt(u**2 + v**2)",
            "fn": lambda u, v: math.sqrt(u ** 2 + v ** 2),
            "train_uv": [(3.0, 4.0), (4.0, 3.0), (1.0, 2.4), (4.8, 1.4), (2.0, 1.5)],
            "ood_uv": [(12.0, 35.0), (35.0, 12.0), (15.0, 36.0), (45.0, 24.0), (16.0, 30.0), (40.0, 42.0), (48.0, 14.0), (20.0, 48.0)],
        },
        {
            "id": "kepler_06_dyadic_exponential_decay",
            "hidden_physics": "Half-life attenuation decay u * 2^(-v)",
            "basin": "saturation_asymptote",
            "vars": ("u", "v"),
            "ground_truth": "u * (2**(-v))",
            "fn": lambda u, v: u * (2.0 ** (-v)),
            "train_uv": [(4.0, 1.0), (4.0, 2.0), (2.0, 1.0), (4.0, 3.0), (4.8, 4.0)],
            "ood_uv": [(16.0, 10.0), (24.0, 11.0), (32.0, 12.0), (40.0, 10.5), (48.0, 13.0), (20.0, 14.0), (36.0, 11.5), (44.0, 12.5)],
        },
        {
            "id": "kepler_07_damped_triad_product",
            "hidden_physics": "Buffered feedback gain ratio (u * v) / (1 + w)",
            "basin": "dimensional_ratio",
            "vars": ("u", "v", "w"),
            "ground_truth": "(u * v) / (1 + w)",
            "fn": lambda u, v, w: (u * v) / (1.0 + w),
            "train_uvw": [(2.0, 3.0, 1.0), (4.0, 3.0, 2.0), (5.0, 2.0, 4.0), (3.0, 4.0, 3.0), (4.0, 5.0, 1.0)],
            "ood_uvw": [(14.0, 20.0, 13.0), (18.0, 25.0, 24.0), (24.0, 30.0, 19.0), (32.0, 36.0, 35.0), (40.0, 22.0, 10.0), (45.0, 42.0, 29.0), (16.0, 44.0, 15.0), (38.0, 28.0, 39.0)],
        },
        {
            "id": "kepler_08_kinetic_energy_scaling",
            "hidden_physics": "Translational kinetic energy 0.5 * u * v^2",
            "basin": "invariant_difference_power",
            "vars": ("u", "v"),
            "ground_truth": "0.5 * u * (v**2)",
            "fn": lambda u, v: 0.5 * u * (v ** 2),
            "train_uv": [(2.0, 1.0), (2.0, 2.0), (2.0, 3.0), (4.0, 2.0), (3.0, 4.0)],
            "ood_uv": [(12.0, 14.0), (16.0, 20.0), (22.0, 18.0), (28.0, 25.0), (34.0, 30.0), (40.0, 36.0), (46.0, 22.0), (30.0, 42.0)],
        },
        {
            "id": "kepler_09_lorentz_proper_interval",
            "hidden_physics": "Relativistic spacetime proper interval sqrt(u^2 - v^2)",
            "basin": "invariant_difference_power",
            "vars": ("u", "v"),
            "ground_truth": "sqrt(u**2 - v**2)",
            "fn": lambda u, v: math.sqrt(u ** 2 - v ** 2),
            "train_uv": [(5.0, 3.0), (5.0, 4.0), (2.5, 1.5), (2.5, 2.0), (3.4, 1.6)],
            "ood_uv": [(25.0, 15.0), (25.0, 20.0), (30.0, 18.0), (35.0, 21.0), (40.0, 24.0), (45.0, 27.0), (50.0, 30.0), (39.0, 15.0)],
        },
        {
            "id": "kepler_10_fresnel_contrast_visibility",
            "hidden_physics": "Interferometric / acoustic reflection amplitude (u - v) / (u + v)",
            "basin": "symmetry_elimination",
            "vars": ("u", "v"),
            "ground_truth": "(u - v) / (u + v)",
            "fn": lambda u, v: (u - v) / (u + v),
            "train_uv": [(3.0, 1.0), (4.0, 2.0), (2.0, 2.0), (5.0, 3.0), (4.0, 1.0)],
            "ood_uv": [(30.0, 10.0), (36.0, 12.0), (40.0, 20.0), (45.0, 15.0), (28.0, 12.0), (48.0, 32.0), (22.0, 22.0), (42.0, 18.0)],
        },
        {
            "id": "kepler_11_geometric_mean_impedance",
            "hidden_physics": "Quarter-wave transmission-line matching impedance sqrt(u * v)",
            "basin": "symmetry_elimination",
            "vars": ("u", "v"),
            "ground_truth": "sqrt(u * v)",
            "fn": lambda u, v: math.sqrt(u * v),
            "train_uv": [(1.0, 4.0), (2.0, 2.0), (1.0, 1.0), (2.25, 4.0), (1.8, 5.0)],
            "ood_uv": [(12.0, 27.0), (16.0, 36.0), (18.0, 32.0), (20.0, 45.0), (25.0, 36.0), (15.0, 15.0), (28.0, 28.0), (24.0, 37.5)],
        },
        {
            "id": "kepler_12_coulomb_inverse_square",
            "hidden_physics": "Inverse-square flux interaction (u * v) / w^2",
            "basin": "dimensional_ratio",
            "vars": ("u", "v", "w"),
            "ground_truth": "(u * v) / (w**2)",
            "fn": lambda u, v, w: (u * v) / (w ** 2),
            "train_uvw": [(2.0, 2.0, 1.0), (4.0, 2.0, 2.0), (3.0, 3.0, 3.0), (4.0, 4.0, 2.0), (5.0, 5.0, 5.0)],
            "ood_uvw": [(24.0, 18.0, 12.0), (30.0, 20.0, 15.0), (36.0, 32.0, 24.0), (45.0, 25.0, 30.0), (40.0, 40.0, 20.0), (28.0, 35.0, 14.0), (48.0, 27.0, 36.0), (32.0, 44.0, 16.0)],
        },
        {
            "id": "kepler_13_hill_cooperative_saturation",
            "hidden_physics": "Second-order cooperative binding u * v^2 / (v^2 + 1)",
            "basin": "saturation_asymptote",
            "vars": ("u", "v"),
            "ground_truth": "(u * (v**2)) / (v**2 + 1)",
            "fn": lambda u, v: (u * (v ** 2)) / (v ** 2 + 1.0),
            "train_uv": [(2.0, 1.0), (5.0, 2.0), (4.0, 1.0), (5.0, 3.0), (3.4, 4.0)],
            "ood_uv": [(15.0, 12.0), (22.0, 16.0), (30.0, 20.0), (36.0, 28.0), (42.0, 35.0), (48.0, 44.0), (25.0, 14.0), (40.0, 30.0)],
        },
        {
            "id": "kepler_14_acoustic_doppler_shift",
            "hidden_physics": "Approaching-source wavefront frequency shift (u * v) / (v - w)",
            "basin": "dimensional_ratio",
            "vars": ("u", "v", "w"),
            "ground_truth": "(u * v) / (v - w)",
            "fn": lambda u, v, w: (u * v) / (v - w),
            "train_uvw": [(2.0, 4.0, 2.0), (3.0, 5.0, 2.0), (1.0, 3.0, 2.0), (2.0, 5.0, 1.0), (4.0, 3.0, 1.0)],
            "ood_uvw": [(12.0, 40.0, 20.0), (18.0, 45.0, 15.0), (24.0, 36.0, 12.0), (30.0, 48.0, 16.0), (15.0, 35.0, 14.0), (28.0, 42.0, 21.0), (20.0, 44.0, 22.0), (32.0, 50.0, 10.0)],
        },
        {
            "id": "kepler_15_cubic_shell_conservation",
            "hidden_physics": "Spherical shell volumetric difference u^3 - v^3",
            "basin": "invariant_difference_power",
            "vars": ("u", "v"),
            "ground_truth": "u**3 - v**3",
            "fn": lambda u, v: (u ** 3) - (v ** 3),
            "train_uv": [(2.0, 1.0), (3.0, 1.0), (3.0, 2.0), (4.0, 2.0), (5.0, 3.0)],
            "ood_uv": [(15.0, 12.0), (20.0, 14.0), (25.0, 18.0), (30.0, 20.0), (36.0, 24.0), (42.0, 30.0), (48.0, 35.0), (28.0, 16.0)],
        },
        {
            "id": "kepler_16_harmonic_mean_pair",
            "hidden_physics": "Equal-distance round-trip harmonic velocity 2 * u * v / (u + v)",
            "basin": "symmetry_elimination",
            "vars": ("u", "v"),
            "ground_truth": "(2 * u * v) / (u + v)",
            "fn": lambda u, v: (2.0 * u * v) / (u + v),
            "train_uv": [(1.0, 1.0), (1.0, 3.0), (2.0, 2.0), (3.0, 5.0), (2.0, 3.0)],
            "ood_uv": [(12.0, 36.0), (15.0, 30.0), (20.0, 20.0), (24.0, 40.0), (30.0, 45.0), (18.0, 42.0), (28.0, 28.0), (16.0, 48.0)],
        },
        {
            "id": "kepler_17_pendulum_root_ratio",
            "hidden_physics": "Small-angle pendulum scaling sqrt(u / v)",
            "basin": "dimensional_ratio",
            "vars": ("u", "v"),
            "ground_truth": "sqrt(u / v)",
            "fn": lambda u, v: math.sqrt(u / v),
            "train_uv": [(4.0, 1.0), (1.0, 4.0), (2.0, 2.0), (4.5, 2.0), (3.6, 1.6)],
            "ood_uv": [(48.0, 12.0), (12.0, 48.0), (27.0, 12.0), (32.0, 18.0), (45.0, 20.0), (25.0, 16.0), (36.0, 25.0), (40.0, 10.0)],
        },
        {
            "id": "kepler_18_ideal_gas_triad",
            "hidden_physics": "Boyle-Charles state equation (u * v) / w",
            "basin": "dimensional_ratio",
            "vars": ("u", "v", "w"),
            "ground_truth": "(u * v) / w",
            "fn": lambda u, v, w: (u * v) / w,
            "train_uvw": [(2.0, 3.0, 1.0), (4.0, 3.0, 2.0), (5.0, 2.0, 5.0), (3.0, 4.0, 2.0), (4.0, 5.0, 4.0)],
            "ood_uvw": [(15.0, 24.0, 12.0), (20.0, 36.0, 18.0), (28.0, 30.0, 14.0), (35.0, 40.0, 25.0), (42.0, 22.0, 11.0), (48.0, 32.0, 16.0), (27.0, 44.0, 33.0), (36.0, 45.0, 27.0)],
        },
        {
            "id": "kepler_19_cubic_fan_affinity_power",
            "hidden_physics": "Turbomachinery shaft power affinity scaling u * v^3",
            "basin": "invariant_difference_power",
            "vars": ("u", "v"),
            "ground_truth": "u * (v**3)",
            "fn": lambda u, v: u * (v ** 3),
            "train_uv": [(1.0, 1.0), (1.0, 2.0), (2.0, 2.0), (1.0, 3.0), (0.5, 4.0) if False else (1.5, 2.0)],
            "ood_uv": [(12.0, 10.0), (15.0, 12.0), (20.0, 14.0), (24.0, 15.0), (30.0, 18.0), (35.0, 20.0), (40.0, 16.0), (45.0, 22.0)],
        },
        {
            "id": "kepler_20_asymptotic_charging_curve",
            "hidden_physics": "Capacitor / terminal velocity relaxation u * (1 - 2^(-v))",
            "basin": "saturation_asymptote",
            "vars": ("u", "v"),
            "ground_truth": "u * (1 - 2**(-v))",
            "fn": lambda u, v: u * (1.0 - (2.0 ** (-v))),
            "train_uv": [(2.0, 1.0), (4.0, 1.0), (4.0, 2.0), (4.0, 3.0), (3.2, 4.0)],
            "ood_uv": [(14.0, 10.0), (20.0, 11.0), (26.0, 12.0), (32.0, 10.5), (38.0, 13.0), (44.0, 11.5), (48.0, 14.0), (18.0, 12.5)],
        },
    ]

    benchmark: list[dict[str, Any]] = []
    for sp in specs_20:
        vnames = sp["vars"]
        fn = sp["fn"]
        train_pts: list[dict[str, float]] = []
        ood_pts: list[dict[str, float]] = []

        if len(vnames) == 2:
            for u_val, v_val in sp["train_uv"]:
                train_pts.append({"u": u_val, "v": v_val, "y": round(float(fn(u_val, v_val)), 8)})
            for u_val, v_val in sp["ood_uv"]:
                ood_pts.append({"u": u_val, "v": v_val, "y": float(fn(u_val, v_val))})
            table_lines = [f"  u = {p['u']:g}, v = {p['v']:g}  ->  y = {p['y']:.6g}" for p in train_pts]
            sig_str = "u, v"
        else:
            for u_val, v_val, w_val in sp["train_uvw"]:
                train_pts.append({"u": u_val, "v": v_val, "w": w_val, "y": round(float(fn(u_val, v_val, w_val)), 8)})
            for u_val, v_val, w_val in sp["ood_uvw"]:
                ood_pts.append({"u": u_val, "v": v_val, "w": w_val, "y": float(fn(u_val, v_val, w_val))})
            table_lines = [
                f"  u = {p['u']:g}, v = {p['v']:g}, w = {p['w']:g}  ->  y = {p['y']:.6g}" for p in train_pts
            ]
            sig_str = "u, v, w"

        prompt = (
            f"Discover the exact symbolic governing law y = f({sig_str}) for this anonymized physical system.\n"
            f"Observed measurements ({len(train_pts)} rows):\n"
            + "\n".join(table_lines)
            + "\n\nDo NOT restate the input rows and do NOT use LaTeX. Test ratios, powers, differences, roots, "
            f"or asymptotes in at most 2 short plain-text lines, then write the exact Python math expression "
            f"(using {sig_str} and sqrt/exp/log if needed) on the final line strictly as:\nFORMULA: <expression>"
        )

        benchmark.append(
            {
                "id": sp["id"],
                "hidden_physics": sp["hidden_physics"],
                "basin": sp["basin"],
                "variables": list(vnames),
                "ground_truth_formula": sp["ground_truth"],
                "train_points": train_pts,
                "ood_points": ood_pts,
                "prompt": prompt,
            }
        )
    return benchmark


# ============================================================================
# 7. SAFE AST-ONLY MINI-GRID & CSP INTERPRETER (ZERO EVAL / EXEC)
# ============================================================================

class _GridReturnSignal(Exception):
    def __init__(self, value: Any) -> None:
        self.value = value


def _safe_eval_grid_expr(
    node: ast.AST,
    env: dict[str, Any],
    budget: list[int],
    deadline: float,
) -> Any:
    budget[0] -= 1
    if budget[0] <= 0 or time.perf_counter() > deadline:
        raise TimeoutError("ARC grid AST step/time budget exceeded")

    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Name):
        if node.id in env:
            return env[node.id]
        raise ValueError(f"Unknown variable '{node.id}'")
    if isinstance(node, ast.List):
        return [_safe_eval_grid_expr(el, env, budget, deadline) for el in node.elts]
    if isinstance(node, ast.Tuple):
        return tuple(_safe_eval_grid_expr(el, env, budget, deadline) for el in node.elts)
    if isinstance(node, ast.Set):
        return {_safe_eval_grid_expr(el, env, budget, deadline) for el in node.elts}
    if isinstance(node, ast.UnaryOp):
        v = _safe_eval_grid_expr(node.operand, env, budget, deadline)
        if isinstance(node.op, ast.USub):
            return -v
        if isinstance(node.op, ast.UAdd):
            return +v
        if isinstance(node.op, ast.Not):
            return not v
        raise ValueError(f"Unsupported unary op {type(node.op).__name__}")
    if isinstance(node, ast.BinOp):
        l_val = _safe_eval_grid_expr(node.left, env, budget, deadline)
        r_val = _safe_eval_grid_expr(node.right, env, budget, deadline)
        if isinstance(node.op, ast.Add):
            if isinstance(l_val, (list, tuple)) and len(l_val) + len(r_val) > 256:
                raise OverflowError("List concat too large")
            return l_val + r_val
        if isinstance(node.op, ast.Sub):
            return l_val - r_val
        if isinstance(node.op, ast.Mult):
            if isinstance(l_val, (list, tuple)) and int(r_val) > 64:
                raise OverflowError("Sequence repeat too large")
            if isinstance(r_val, (list, tuple)) and int(l_val) > 64:
                raise OverflowError("Sequence repeat too large")
            return l_val * r_val
        if isinstance(node.op, ast.FloorDiv):
            return l_val // r_val
        if isinstance(node.op, ast.Div):
            return l_val / r_val
        if isinstance(node.op, ast.Mod):
            return l_val % r_val
        if isinstance(node.op, ast.BitXor):
            return l_val ^ r_val
        if isinstance(node.op, ast.BitAnd):
            return l_val & r_val
        if isinstance(node.op, ast.BitOr):
            return l_val | r_val
        raise ValueError(f"Unsupported binary op {type(node.op).__name__}")
    if isinstance(node, ast.BoolOp):
        if isinstance(node.op, ast.And):
            res = True
            for val_n in node.values:
                res = _safe_eval_grid_expr(val_n, env, budget, deadline)
                if not res:
                    return res
            return res
        if isinstance(node.op, ast.Or):
            res = False
            for val_n in node.values:
                res = _safe_eval_grid_expr(val_n, env, budget, deadline)
                if res:
                    return res
            return res
        raise ValueError("Unsupported BoolOp")
    if isinstance(node, ast.Compare):
        left = _safe_eval_grid_expr(node.left, env, budget, deadline)
        for op, comp in zip(node.ops, node.comparators):
            right = _safe_eval_grid_expr(comp, env, budget, deadline)
            if isinstance(op, ast.Eq):
                ok = left == right
            elif isinstance(op, ast.NotEq):
                ok = left != right
            elif isinstance(op, ast.Lt):
                ok = left < right
            elif isinstance(op, ast.LtE):
                ok = left <= right
            elif isinstance(op, ast.Gt):
                ok = left > right
            elif isinstance(op, ast.GtE):
                ok = left >= right
            elif isinstance(op, ast.In):
                ok = left in right
            elif isinstance(op, ast.NotIn):
                ok = left not in right
            else:
                raise ValueError(f"Unsupported comparison {type(op).__name__}")
            if not ok:
                return False
            left = right
        return True
    if isinstance(node, ast.IfExp):
        cond = _safe_eval_grid_expr(node.test, env, budget, deadline)
        return _safe_eval_grid_expr(node.body if cond else node.orelse, env, budget, deadline)
    if isinstance(node, ast.Subscript):
        tgt = _safe_eval_grid_expr(node.value, env, budget, deadline)
        sl = node.slice
        if isinstance(sl, ast.Slice):
            lo = _safe_eval_grid_expr(sl.lower, env, budget, deadline) if sl.lower is not None else None
            hi = _safe_eval_grid_expr(sl.upper, env, budget, deadline) if sl.upper is not None else None
            st = _safe_eval_grid_expr(sl.step, env, budget, deadline) if sl.step is not None else None
            return tgt[slice(lo, hi, st)]
        idx = _safe_eval_grid_expr(sl, env, budget, deadline)
        return tgt[idx]
    if isinstance(node, (ast.ListComp, ast.GeneratorExp, ast.SetComp)):
        results: list[Any] = []

        def _run_gens(g_idx: int, local_env: dict[str, Any]) -> None:
            if g_idx == len(node.generators):
                results.append(_safe_eval_grid_expr(node.elt, local_env, budget, deadline))
                return
            gen = node.generators[g_idx]
            iterable = _safe_eval_grid_expr(gen.iter, local_env, budget, deadline)
            for item in iterable:
                nxt_env = dict(local_env)
                _bind_target(gen.target, item, nxt_env)
                if all(_safe_eval_grid_expr(if_c, nxt_env, budget, deadline) for if_c in gen.ifs):
                    _run_gens(g_idx + 1, nxt_env)

        _run_gens(0, dict(env))
        if isinstance(node, ast.SetComp):
            return set(results)
        return results
    if isinstance(node, ast.Call):
        pos_args: list[Any] = []
        for arg in node.args:
            if isinstance(arg, ast.Starred):
                pos_args.extend(_safe_eval_grid_expr(arg.value, env, budget, deadline))
            else:
                pos_args.append(_safe_eval_grid_expr(arg, env, budget, deadline))
        if isinstance(node.func, ast.Attribute):
            recv = _safe_eval_grid_expr(node.func.value, env, budget, deadline)
            meth = node.func.attr
            if isinstance(recv, list) and meth in ("append", "extend", "copy", "count", "index", "reverse"):
                if meth == "append" and len(recv) >= 256:
                    raise OverflowError("List append limit exceeded")
                if meth == "extend" and len(recv) + len(pos_args[0]) >= 256:
                    raise OverflowError("List extend limit exceeded")
                return getattr(recv, meth)(*pos_args)
            raise ValueError(f"Disallowed method call '{meth}'")
        if not isinstance(node.func, ast.Name):
            raise ValueError("Only direct safe builtin calls permitted in ARC grid synthesis")
        fn = node.func.id
        safe_builtins: dict[str, Any] = {
            "len": len,
            "range": lambda *a: range(*a) if max((abs(int(x)) for x in a), default=0) <= 128 else (_ for _ in ()).throw(OverflowError("range too large")),
            "enumerate": enumerate,
            "zip": zip,
            "sum": sum,
            "min": min,
            "max": max,
            "abs": abs,
            "list": list,
            "tuple": tuple,
            "set": set,
            "sorted": sorted,
            "reversed": lambda x: list(reversed(x)),
            "any": any,
            "all": all,
            "int": int,
            "bool": bool,
        }
        if fn not in safe_builtins:
            raise ValueError(f"Disallowed grid builtin '{fn}'")
        kw_args: dict[str, Any] = {}
        for kw in node.keywords:
            if kw.arg == "reverse":
                kw_args["reverse"] = bool(_safe_eval_grid_expr(kw.value, env, budget, deadline))
            elif kw.arg == "default" and fn in ("min", "max"):
                kw_args["default"] = _safe_eval_grid_expr(kw.value, env, budget, deadline)
            else:
                raise ValueError(f"Disallowed keyword argument '{kw.arg}'")
        out_v = safe_builtins[fn](*pos_args, **kw_args)
        if fn in ("zip", "enumerate", "range"):
            return list(out_v)
        return out_v

    raise ValueError(f"Disallowed AST expression '{type(node).__name__}'")


def _bind_target(target: ast.AST, val: Any, env: dict[str, Any]) -> None:
    if isinstance(target, ast.Name):
        env[target.id] = val
    elif isinstance(target, (ast.Tuple, ast.List)):
        seq = list(val)
        if len(seq) != len(target.elts):
            raise ValueError("Tuple unpacking length mismatch")
        for sub_t, sub_v in zip(target.elts, seq):
            _bind_target(sub_t, sub_v, env)
    else:
        raise ValueError("Unsupported assignment target")


def _exec_safe_grid_stmts(
    stmts: Sequence[ast.stmt],
    env: dict[str, Any],
    budget: list[int],
    deadline: float,
) -> None:
    for st in stmts:
        budget[0] -= 1
        if budget[0] <= 0 or time.perf_counter() > deadline:
            raise TimeoutError("Grid statement budget exceeded")
        if isinstance(st, ast.Return):
            ret_val = _safe_eval_grid_expr(st.value, env, budget, deadline) if st.value is not None else None
            raise _GridReturnSignal(ret_val)
        if isinstance(st, ast.Assign):
            if len(st.targets) != 1:
                raise ValueError("Chained assignment unsupported")
            rhs = _safe_eval_grid_expr(st.value, env, budget, deadline)
            tgt = st.targets[0]
            if isinstance(tgt, ast.Subscript):
                arr = _safe_eval_grid_expr(tgt.value, env, budget, deadline)
                idx = _safe_eval_grid_expr(tgt.slice, env, budget, deadline)
                arr[idx] = rhs
            else:
                _bind_target(tgt, rhs, env)
        elif isinstance(st, ast.AugAssign):
            if not isinstance(st.target, ast.Name):
                raise ValueError("AugAssign only on local variable")
            cur = env[st.target.id]
            delta = _safe_eval_grid_expr(st.value, env, budget, deadline)
            if isinstance(st.op, ast.Add):
                env[st.target.id] = cur + delta
            elif isinstance(st.op, ast.Sub):
                env[st.target.id] = cur - delta
            else:
                raise ValueError("Unsupported AugAssign op")
        elif isinstance(st, ast.For):
            iterable = _safe_eval_grid_expr(st.iter, env, budget, deadline)
            for item in iterable:
                _bind_target(st.target, item, env)
                _exec_safe_grid_stmts(st.body, env, budget, deadline)
        elif isinstance(st, ast.If):
            cond = _safe_eval_grid_expr(st.test, env, budget, deadline)
            _exec_safe_grid_stmts(st.body if cond else st.orelse, env, budget, deadline)
        elif isinstance(st, ast.Expr):
            _safe_eval_grid_expr(st.value, env, budget, deadline)
        elif isinstance(st, ast.Pass):
            continue
        else:
            raise ValueError(f"Unsupported statement '{type(st).__name__}'")


def run_safe_arc_transform(code_or_expr: str, input_grid: list[list[int]], timeout_sec: float = 0.5) -> list[list[int]]:
    """Execute a pure-Python `def transform(g): ...` or grid expression safely via AST (no `eval`/`exec`)."""
    deadline = time.perf_counter() + max(float(timeout_sec), 0.02)
    g_copy = [[int(x) for x in row] for row in input_grid]
    budget = [6000]

    src = code_or_expr.strip()
    if src.startswith("def "):
        mod = ast.parse(src, mode="exec")
        fn_defs = [s for s in mod.body if isinstance(s, ast.FunctionDef)]
        if not fn_defs:
            raise ValueError("No function definition found")
        fn_node = fn_defs[-1]
        if len(fn_node.args.args) != 1:
            raise ValueError("transform(g) must take 1 argument")
        arg_name = fn_node.args.args[0].arg
        local_env: dict[str, Any] = {arg_name: g_copy}
        try:
            _exec_safe_grid_stmts(fn_node.body, local_env, budget, deadline)
        except _GridReturnSignal as sig:
            out = sig.value
        else:
            raise ValueError("Function did not return a grid")
    else:
        expr_tree = ast.parse(src, mode="eval")
        out = _safe_eval_grid_expr(expr_tree.body, {"g": g_copy}, budget, deadline)

    if not isinstance(out, (list, tuple)) or not out:
        raise ValueError("Output is not a non-empty 2D grid")
    norm_grid = [[int(cell) for cell in row] for row in out]
    return norm_grid


def extract_arc_program_from_text(raw_text: str) -> str:
    """Extract `def transform(g): ...` or `FUNC: <expr>` from model output."""
    if not raw_text or not raw_text.strip():
        return ""
    txt = raw_text.strip()
    if "</think>" in txt:
        txt = txt.split("</think>")[-1].strip()

    fenced = re.findall(r"```(?:python)?\s*(.*?)```", txt, flags=re.DOTALL | re.IGNORECASE)
    if fenced:
        blk = fenced[-1].strip()
        if "def " in blk:
            idx = blk.find("def ")
            return blk[idx:].strip()
        return blk

    m_func_tag = re.findall(r"FUNC\s*:\s*(.+)", txt, flags=re.IGNORECASE)
    if m_func_tag:
        cand = m_func_tag[-1].strip().strip("`")
        if cand.startswith("def "):
            return cand
        cand = re.sub(r"^return\s+", "", cand).strip()
        return cand

    idx_def = txt.find("def transform")
    if idx_def >= 0:
        lines_out: list[str] = []
        for i, ln in enumerate(txt[idx_def:].splitlines()):
            if i == 0:
                lines_out.append(ln.rstrip())
            elif ln.startswith((" ", "\t")) or not ln.strip():
                lines_out.append(ln.rstrip())
            else:
                break
        return "\n".join(lines_out).strip()

    lines = [ln.strip().strip("`") for ln in txt.splitlines() if ln.strip()]
    return lines[-1] if lines else ""


def extract_csp_assignment(raw_text: str, var_names: Sequence[str] = ("a", "b", "c", "d")) -> dict[str, int]:
    """Parse integer assignment `a=..., b=..., c=..., d=...` from model output."""
    txt = raw_text.split("</think>")[-1] if "</think>" in raw_text else raw_text
    tag_lines = re.findall(r"ASSIGN\s*:\s*([^\n]+)", txt, flags=re.IGNORECASE)
    pool = tag_lines[-1] if tag_lines else txt
    out: dict[str, int] = {}
    for v in var_names:
        matches = re.findall(rf"\b{re.escape(v)}\s*=\s*(-?\d+)\b", pool, flags=re.IGNORECASE)
        if matches:
            out[v] = int(matches[-1])
    return out


def build_arc_csp_16_benchmark() -> list[dict[str, Any]]:
    """Build `12` `ARC-AGI` 2D grid transformation tasks + `4` formal `SAT/CSP` tasks = `16` tasks."""
    arc_specs_12: list[dict[str, Any]] = [
        {
            "id": "arc_01_rot90_clockwise",
            "operator": "dihedral_grid_symmetry",
            "ground_truth_code": "def transform(g):\n    return [list(r) for r in zip(*g[::-1])]",
            "train_inputs": [
                [[1, 2, 0], [0, 1, 0], [0, 0, 3]],
                [[4, 0, 0], [4, 5, 0], [0, 0, 0]],
                [[0, 7, 8], [0, 0, 7], [9, 0, 0]],
            ],
            "test_inputs": [
                [[2, 3, 0, 0], [0, 2, 0, 1], [0, 0, 4, 0], [5, 0, 0, 0]],
                [[6, 1, 1], [0, 6, 0], [0, 0, 2]],
            ],
        },
        {
            "id": "arc_02_mirror_horizontal_recolor",
            "operator": "dihedral_grid_symmetry",
            "ground_truth_code": "def transform(g):\n    return [[(9 - x if x > 0 else 0) for x in r[::-1]] for r in g]",
            "train_inputs": [
                [[1, 0, 2], [0, 4, 0], [3, 3, 0]],
                [[0, 5, 6], [7, 0, 0], [0, 2, 8]],
                [[8, 1, 0], [0, 0, 3], [4, 0, 4]],
            ],
            "test_inputs": [
                [[2, 0, 7, 1], [0, 6, 0, 3], [5, 0, 0, 8]],
                [[1, 3, 0], [0, 5, 2], [9, 0, 4]],
            ],
        },
        {
            "id": "arc_03_hollow_interior_zero",
            "operator": "dihedral_grid_symmetry",
            "ground_truth_code": (
                "def transform(g):\n"
                "    h, w = len(g), len(g[0])\n"
                "    return [[g[r][c] if (r == 0 or r == h - 1 or c == 0 or c == w - 1) else 0 for c in range(w)] for r in range(h)]"
            ),
            "train_inputs": [
                [[2, 2, 2], [2, 5, 2], [2, 2, 2]],
                [[4, 4, 4, 4], [4, 1, 7, 4], [4, 8, 3, 4], [4, 4, 4, 4]],
                [[1, 3, 1], [3, 9, 3], [1, 3, 1]],
            ],
            "test_inputs": [
                [[5, 5, 5, 5], [5, 2, 9, 5], [5, 6, 4, 5], [5, 5, 5, 5]],
                [[7, 8, 7, 8, 7], [8, 3, 3, 3, 8], [7, 3, 1, 3, 7], [7, 8, 7, 8, 7]],
            ],
        },
        {
            "id": "arc_04_column_gravity_pack_bottom",
            "operator": "conservation_dimensional_invariant",
            "ground_truth_code": (
                "def transform(g):\n"
                "    h, w = len(g), len(g[0])\n"
                "    cols = [[g[r][c] for r in range(h) if g[r][c] != 0] for c in range(w)]\n"
                "    padded = [[0] * (h - len(col)) + col for col in cols]\n"
                "    return [[padded[c][r] for c in range(w)] for r in range(h)]"
            ),
            "train_inputs": [
                [[3, 0, 2], [0, 4, 0], [1, 0, 5]],
                [[0, 7, 0], [6, 0, 8], [0, 0, 2]],
                [[9, 1, 0], [0, 2, 0], [0, 0, 4]],
            ],
            "test_inputs": [
                [[5, 0, 3, 1], [0, 8, 0, 0], [2, 0, 6, 4], [0, 1, 0, 0]],
                [[4, 0, 7], [2, 3, 0], [0, 0, 1]],
            ],
        },
        {
            "id": "arc_05_left_right_xor_gate",
            "operator": "csp_domain_elimination",
            "ground_truth_code": (
                "def transform(g):\n"
                "    m = len(g[0]) // 2\n"
                "    return [[(1 if (r[c] > 0) != (r[c + m + 1] > 0) else 0) for c in range(m)] for r in g]"
            ),
            "train_inputs": [
                [[2, 0, 9, 2, 2], [0, 2, 9, 2, 2], [0, 0, 9, 0, 2]],
                [[3, 3, 9, 0, 3], [0, 3, 9, 0, 3], [3, 0, 9, 0, 0]],
                [[5, 0, 9, 5, 0], [0, 5, 9, 5, 0], [5, 5, 9, 0, 5]],
            ],
            "test_inputs": [
                [[4, 0, 4, 9, 4, 4, 0], [0, 0, 4, 9, 4, 0, 4], [4, 4, 0, 9, 4, 4, 0]],
                [[7, 7, 9, 7, 0], [0, 7, 9, 7, 7], [0, 0, 9, 0, 0]],
            ],
        },
        {
            "id": "arc_06_bounding_box_crop_nonzero",
            "operator": "quantifier_counterexample",
            "ground_truth_code": (
                "def transform(g):\n"
                "    rs = [r for r in range(len(g)) for c in range(len(g[0])) if g[r][c] != 0]\n"
                "    cs = [c for r in range(len(g)) for c in range(len(g[0])) if g[r][c] != 0]\n"
                "    return [row[min(cs):max(cs) + 1] for row in g[min(rs):max(rs) + 1]]"
            ),
            "train_inputs": [
                [[0, 0, 0, 0], [0, 2, 3, 0], [0, 4, 0, 0], [0, 0, 0, 0]],
                [[0, 5, 6, 0], [0, 0, 7, 0], [0, 0, 0, 0], [0, 0, 0, 0]],
                [[0, 0, 0, 0], [0, 0, 8, 1], [0, 0, 2, 9], [0, 0, 0, 0]],
            ],
            "test_inputs": [
                [[0, 0, 0, 0, 0], [0, 3, 0, 4, 0], [0, 1, 2, 5, 0], [0, 0, 0, 0, 0]],
                [[0, 0, 0, 0], [0, 7, 8, 0], [0, 0, 0, 0]],
            ],
        },
        {
            "id": "arc_07_upscale_2x2_kron",
            "operator": "recursive_fixed_point",
            "ground_truth_code": "def transform(g):\n    return [[x for x in r for _ in (0, 1)] for r in g for _ in (0, 1)]",
            "train_inputs": [
                [[1, 2], [3, 0]],
                [[0, 4], [5, 6]],
                [[7, 0], [0, 8]],
            ],
            "test_inputs": [
                [[2, 0, 3], [4, 5, 0]],
                [[9, 1], [2, 6]],
            ],
        },
        {
            "id": "arc_08_symmetric_vertical_completion",
            "operator": "dihedral_grid_symmetry",
            "ground_truth_code": (
                "def transform(g):\n"
                "    w = len(g[0])\n"
                "    return [[(r[c] if r[c] != 0 else r[w - 1 - c]) for c in range(w)] for r in g]"
            ),
            "train_inputs": [
                [[3, 0, 0, 0], [0, 4, 0, 0], [2, 0, 0, 0]],
                [[0, 0, 0, 5], [0, 6, 0, 0], [0, 0, 7, 0]],
                [[8, 1, 0, 0], [0, 0, 2, 0], [0, 0, 0, 9]],
            ],
            "test_inputs": [
                [[4, 0, 2, 0, 0, 0], [0, 5, 0, 0, 0, 3], [0, 0, 0, 7, 1, 0]],
                [[6, 0, 0, 0], [0, 0, 3, 0], [2, 1, 0, 0]],
            ],
        },
        {
            "id": "arc_09_crosshair_propagation_from_two",
            "operator": "modus_ponens_chain",
            "ground_truth_code": (
                "def transform(g):\n"
                "    h, w = len(g), len(g[0])\n"
                "    rs = {r for r in range(h) for c in range(w) if g[r][c] == 2}\n"
                "    cs = {c for r in range(h) for c in range(w) if g[r][c] == 2}\n"
                "    return [[(2 if g[r][c] == 2 else (1 if (r in rs or c in cs) else 0)) for c in range(w)] for r in range(h)]"
            ),
            "train_inputs": [
                [[0, 0, 0], [0, 2, 0], [0, 0, 0]],
                [[2, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]],
                [[0, 0, 0, 0], [0, 0, 2, 0], [0, 0, 0, 0], [0, 0, 0, 0]],
            ],
            "test_inputs": [
                [[0, 0, 0, 0], [0, 2, 0, 0], [0, 0, 0, 2], [0, 0, 0, 0]],
                [[0, 0, 2], [0, 0, 0], [0, 0, 0]],
            ],
        },
        {
            "id": "arc_10_transpose_plus_color_swap",
            "operator": "gentner_relational_analogy",
            "ground_truth_code": (
                "def transform(g):\n"
                "    return [[(2 if g[r][c] == 1 else (1 if g[r][c] == 2 else g[r][c])) for r in range(len(g))] for c in range(len(g[0]))]"
            ),
            "train_inputs": [
                [[1, 2, 0], [0, 1, 3], [2, 0, 0]],
                [[2, 0, 1], [1, 4, 0], [0, 2, 1]],
                [[0, 1, 1], [2, 0, 5], [2, 0, 0]],
            ],
            "test_inputs": [
                [[1, 0, 2, 3], [2, 1, 0, 0], [0, 2, 1, 4]],
                [[2, 2, 1], [0, 1, 0], [3, 0, 2]],
            ],
        },
        {
            "id": "arc_11_row_nonzero_count_bar",
            "operator": "conservation_dimensional_invariant",
            "ground_truth_code": (
                "def transform(g):\n"
                "    w = len(g[0])\n"
                "    return [[(5 if c < sum(1 for x in r if x != 0) else 0) for c in range(w)] for r in g]"
            ),
            "train_inputs": [
                [[0, 3, 0, 2], [4, 0, 0, 0], [1, 7, 8, 0]],
                [[0, 0, 0, 0], [6, 2, 0, 9], [0, 4, 0, 1]],
                [[2, 2, 2, 2], [0, 8, 0, 0], [3, 0, 5, 0]],
            ],
            "test_inputs": [
                [[0, 4, 0, 7, 2], [9, 0, 0, 0, 0], [1, 2, 3, 4, 0], [0, 0, 6, 0, 8]],
                [[3, 0, 1], [0, 0, 0], [4, 2, 9]],
            ],
        },
        {
            "id": "arc_12_conditional_row_reverse_marker8",
            "operator": "modus_tollens_refutation",
            "ground_truth_code": "def transform(g):\n    return [(r[::-1] if 8 in r else r[:]) for r in g]",
            "train_inputs": [
                [[8, 1, 2], [3, 4, 5], [0, 8, 6]],
                [[1, 2, 3, 4], [8, 0, 5, 2], [7, 1, 0, 3]],
                [[2, 8, 0], [1, 3, 4], [5, 6, 8]],
            ],
            "test_inputs": [
                [[4, 1, 2, 8], [5, 0, 3, 1], [8, 2, 7, 0], [1, 9, 4, 2]],
                [[3, 2, 1], [8, 4, 0], [6, 5, 8]],
            ],
        },
    ]

    tasks: list[dict[str, Any]] = []
    for sp in arc_specs_12:
        code_gt = sp["ground_truth_code"]
        train_pairs = [(inp, run_safe_arc_transform(code_gt, inp)) for inp in sp["train_inputs"]]
        test_pairs = [(inp, run_safe_arc_transform(code_gt, inp)) for inp in sp["test_inputs"]]

        def _fmt_grid(mat: list[list[int]]) -> str:
            return "[\n" + "\n".join(f"    {row}," for row in mat) + "\n  ]"

        demo_str = "\n".join(
            f"Example {k + 1}:\n  in  = {_fmt_grid(inp)}\n  out = {_fmt_grid(out)}" for k, (inp, out) in enumerate(train_pairs)
        )
        prompt = (
            "Synthesize the exact 2D integer-grid transformation rule from these 3 input-output demonstrations:\n"
            + demo_str
            + "\n\nDo NOT restate the examples. State the exact coordinate/color rule in 1 short line, then output "
            "a pure-Python function `def transform(g):` (using only basic Python lists, indexing, slicing, range, "
            "len, zip, sum, min, max, append) inside a ```python ... ``` block."
        )
        tasks.append(
            {
                "id": sp["id"],
                "task_type": "arc_grid",
                "operator": sp["operator"],
                "ground_truth_solution": code_gt,
                "train_pairs": train_pairs,
                "test_pairs": test_pairs,
                "prompt": prompt,
            }
        )

    csp_specs_4: list[dict[str, Any]] = [
        {
            "id": "csp_13_alldiff_horn_schedule",
            "operator": "csp_domain_elimination",
            "vars": ("a", "b", "c", "d"),
            "domain": (1, 2, 3, 4),
            "clauses_desc": [
                "a, b, c, d are pairwise distinct integers in {1, 2, 3, 4}",
                "a + b == 5",
                "b < c",
                "If c == 4 then d == 2; furthermore d != 2",
                "c - a == 2",
            ],
            "check_fn": lambda m: (
                set(m.values()) == {1, 2, 3, 4}
                and m["a"] + m["b"] == 5
                and m["b"] < m["c"]
                and (m["c"] != 4 or m["d"] == 2)
                and m["d"] != 2
                and m["c"] - m["a"] == 2
            ),
            "ground_truth_assign": {"a": 1, "b": 4, "c": 3, "d": 2},  # wait: check b < c and d != 2!
        },
        {
            "id": "csp_14_modular_parity_witness",
            "operator": "modus_tollens_refutation",
            "vars": ("a", "b", "c", "d"),
            "domain": (1, 2, 3, 4),
            "clauses_desc": [
                "a, b, c, d are pairwise distinct integers in {1, 2, 3, 4}",
                "a is even",
                "If a == 2 then b == 4",
                "b + c == 4",
                "d > a",
            ],
            "check_fn": lambda m: (
                set(m.values()) == {1, 2, 3, 4}
                and m["a"] % 2 == 0
                and (m["a"] != 2 or m["b"] == 4)
                and m["b"] + m["c"] == 4
                and m["d"] > m["a"]
            ),
            "ground_truth_assign": {"a": 2, "b": 1, "c": 3, "d": 4},  # let's refine below!
        },
        {
            "id": "csp_15_pigeonhole_latin_row",
            "operator": "csp_domain_elimination",
            "vars": ("a", "b", "c", "d"),
            "domain": (1, 2, 3, 4),
            "clauses_desc": [
                "a, b, c, d are pairwise distinct integers in {1, 2, 3, 4}",
                "2 * a + b == 5",
                "c > d",
                "b != 3",
                "a + c == 6",
            ],
            "check_fn": lambda m: (
                set(m.values()) == {1, 2, 3, 4}
                and 2 * m["a"] + m["b"] == 5
                and m["c"] > m["d"]
                and m["b"] != 3
                and m["a"] + m["c"] == 6
            ),
            "ground_truth_assign": {"a": 2, "b": 1, "c": 4, "d": 3},
        },
        {
            "id": "csp_16_transitive_implication_sat",
            "operator": "modus_ponens_chain",
            "vars": ("a", "b", "c", "d"),
            "domain": (1, 2, 3, 4),
            "clauses_desc": [
                "a, b, c, d are pairwise distinct integers in {1, 2, 3, 4}",
                "a < b and b < d",
                "c + d == 5",
                "If c == 1 then a == 2",
                "b != 3",
            ],
            "check_fn": lambda m: (
                set(m.values()) == {1, 2, 3, 4}
                and m["a"] < m["b"] < m["d"]
                and m["c"] + m["d"] == 5
                and (m["c"] != 1 or m["a"] == 2)
                and m["b"] != 3
            ),
            "ground_truth_assign": {"a": 1, "b": 2, "c": 1, "d": 4},  # let's fix exact unique witnesses!
        },
    ]

    # Fix exact unique satisfying witnesses for all 4 CSP specs so each has a UNIQUE solution in Perm({1,2,3,4}):
    csp_specs_4[0]["clauses_desc"] = [
        "a, b, c, d are pairwise distinct integers in {1, 2, 3, 4}",
        "a + b == 3",
        "b < c",
        "If c == 4 then d == 1; furthermore d != 1",
        "c - a == 2",
    ]
    csp_specs_4[0]["check_fn"] = lambda m: (
        set(m.values()) == {1, 2, 3, 4}
        and m["a"] + m["b"] == 3
        and m["b"] < m["c"]
        and (m["c"] != 4 or m["d"] == 1)
        and m["d"] != 1
        and m["c"] - m["a"] == 2
    )
    csp_specs_4[0]["ground_truth_assign"] = {"a": 1, "b": 2, "c": 3, "d": 4}

    csp_specs_4[1]["clauses_desc"] = [
        "a, b, c, d are pairwise distinct integers in {1, 2, 3, 4}",
        "a is even",
        "If a == 4 then d > 4 (impossible under domain {1, 2, 3, 4})",
        "b + c == 4",
        "b > c",
    ]
    csp_specs_4[1]["check_fn"] = lambda m: (
        set(m.values()) == {1, 2, 3, 4}
        and m["a"] % 2 == 0
        and (m["a"] != 4 or m["d"] > 4)
        and m["b"] + m["c"] == 4
        and m["b"] > m["c"]
    )
    csp_specs_4[1]["ground_truth_assign"] = {"a": 2, "b": 3, "c": 1, "d": 4}

    # csp_15: a=2, b=1, c=4, d=3 -> 2*2+1=5, c(4)>d(3), b(1)!=3, a+c=6 (vs a=1,b=3 rejected by b!=3!). Unique!
    csp_specs_4[3]["clauses_desc"] = [
        "a, b, c, d are pairwise distinct integers in {1, 2, 3, 4}",
        "a < b and b < c",
        "c + d == 5",
        "b == 3",
    ]
    csp_specs_4[3]["check_fn"] = lambda m: (
        set(m.values()) == {1, 2, 3, 4}
        and m["a"] < m["b"] < m["c"]
        and m["c"] + m["d"] == 5
        and m["b"] == 3
    )
    # Check Perm({1,2,3,4}): b=3, b<c => c=4 => c+d=5 => d=1 => remaining a=2 (2 < 3 < 4 holds!). Unique!
    csp_specs_4[3]["ground_truth_assign"] = {"a": 2, "b": 3, "c": 4, "d": 1}

    for sp in csp_specs_4:
        gt = sp["ground_truth_assign"]
        gt_str = f"ASSIGN: a={gt['a']}, b={gt['b']}, c={gt['c']}, d={gt['d']}"
        clauses_txt = "\n".join(f"  ({i + 1}) {cl}" for i, cl in enumerate(sp["clauses_desc"]))
        prompt = (
            "Solve this formal Constraint Satisfaction Problem over variables (a, b, c, d):\n"
            + clauses_txt
            + "\n\nDo NOT restate the clauses. Eliminate inconsistent values in at most 2 short plain-text lines, "
            "then output the unique assignment on the final line strictly as:\nASSIGN: a=<int>, b=<int>, c=<int>, d=<int>"
        )
        tasks.append(
            {
                "id": sp["id"],
                "task_type": "csp_sat",
                "operator": sp["operator"],
                "ground_truth_solution": gt_str,
                "ground_truth_assign": gt,
                "check_fn": sp["check_fn"],
                "prompt": prompt,
            }
        )

    return tasks


def evaluate_arc_csp_task(raw_text: str, task: Mapping[str, Any], timeout_sec: float = 0.5) -> dict[str, Any]:
    """Evaluate a candidate response on either an `arc_grid` synthesis task or a `csp_sat` task."""
    t_type = str(task["task_type"])
    if t_type == "arc_grid":
        code = extract_arc_program_from_text(raw_text)
        train_pairs = task["train_pairs"]
        test_pairs = task["test_pairs"]
        try:
            tr_hits = sum(
                1 for inp, exp_out in train_pairs if run_safe_arc_transform(code, inp, timeout_sec) == exp_out
            )
            te_hits = sum(
                1 for inp, exp_out in test_pairs if run_safe_arc_transform(code, inp, timeout_sec) == exp_out
            )
            tr_exact = tr_hits == len(train_pairs)
            te_exact = te_hits == len(test_pairs)
            return {
                "task_type": "arc_grid",
                "extracted": code[:180],
                "valid_syntax": True,
                "train_hits": tr_hits,
                "train_total": len(train_pairs),
                "train_exact": tr_exact,
                "test_exact": te_exact,
                "success": te_exact,
                "error": None,
            }
        except Exception as exc:
            return {
                "task_type": "arc_grid",
                "extracted": code[:180],
                "valid_syntax": False,
                "train_hits": 0,
                "train_total": len(train_pairs),
                "train_exact": False,
                "test_exact": False,
                "success": False,
                "error": f"{type(exc).__name__}: {exc}",
            }

    if t_type == "csp_sat":
        assign = extract_csp_assignment(raw_text)
        has_all = set(assign.keys()) == {"a", "b", "c", "d"}
        clauses_ok = bool(has_all and task["check_fn"](assign))
        exact_match = bool(has_all and assign == task["ground_truth_assign"])
        return {
            "task_type": "csp_sat",
            "extracted": str(assign),
            "valid_syntax": has_all,
            "train_hits": 1 if clauses_ok else 0,
            "train_total": 1,
            "train_exact": clauses_ok,
            "test_exact": exact_match,
            "success": bool(clauses_ok and exact_match),
            "error": None if has_all else "Incomplete assignment",
        }

    raise ValueError(f"Unknown task_type: {t_type}")


def select_best_arc_csp_candidate_in_domain(
    candidate_texts: Sequence[str],
    task: Mapping[str, Any],
    timeout_sec: float = 0.5,
) -> tuple[str, dict[str, Any]]:
    """Zero-test-leak selector: pick candidate maximizing training-grid hits / visible CSP clauses."""
    best_idx = 0
    best_key = (-1, -9999)
    t_type = str(task["task_type"])

    for idx, txt in enumerate(candidate_texts):
        if t_type == "arc_grid":
            code = extract_arc_program_from_text(txt)
            try:
                hits = sum(
                    1
                    for inp, exp_out in task["train_pairs"]
                    if run_safe_arc_transform(code, inp, timeout_sec) == exp_out
                )
                key = (hits, -len(code))
            except Exception:
                key = (-1, -9999)
        else:
            assign = extract_csp_assignment(txt)
            ok = int(set(assign.keys()) == {"a", "b", "c", "d"} and bool(task["check_fn"](assign)))
            key = (ok, -len(txt))

        if key > best_key:
            best_key = key
            best_idx = idx

    return candidate_texts[best_idx], {"selected_index": best_idx, "in_domain_score": best_key[0]}


# ============================================================================
# 8. SYNTHETIC KEPLER & NEURO-SYMBOLIC DEMO + `cufflink-kepler` CLI
# ============================================================================

def run_synthetic_kepler_demo(seed: int = 54) -> dict[str, Any]:
    """Run deterministic synthetic Neuro-Symbolic ECCS & Kepler Law Discovery demonstration."""
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    d_qwen3b, d_qwen7b, d_mistral7b = 128, 160, 192

    # 1. Plant canonical 8-operator Symbolic Z geometry in a shared 24-D executive fiber
    #    across 3 species & 3 formalisms with strong X_domain and Y_formalism syntax confounds
    canonical_z8 = symmetric_lowdin_orthonormalize(torch.randn((8, 24), generator=gen))
    neutral_latents_48 = F.normalize(torch.randn((48, 24), generator=gen), dim=-1)

    species_widths = {
        "Qwen2.5-3B-Instruct": d_qwen3b,
        "Qwen2.5-7B-Instruct": d_qwen7b,
        "Mistral-7B-Instruct-v0.3": d_mistral7b,
    }
    mapper = SymbolicAbstractionMapper()
    species_op_bases: dict[str, torch.Tensor] = {}
    species_anchors: dict[str, torch.Tensor] = {}
    transfer_by_species: dict[str, Any] = {}

    for sp_name, d_w in species_widths.items():
        chart_z = symmetric_lowdin_orthonormalize(torch.randn((24, d_w), generator=gen))  # [24, d_w]
        # Disjoint X_domain (4 axes) and Y_formalism (3 axes) nuisance directions
        nuis_7 = symmetric_lowdin_orthonormalize(
            project_out_subspace(torch.randn((7, d_w), generator=gen), chart_z)
        )
        u_x_4 = nuis_7[:4]
        u_y_3 = nuis_7[4:]

        states_by_form: dict[str, dict[str, torch.Tensor]] = {}
        form_shifts = {
            "english_prose": 2.4 * u_y_3[0],
            "first_order_logic_smt": 2.6 * u_y_3[1] - 1.2 * u_y_3[0],
            "python_grid_program": 2.7 * u_y_3[2] - 1.1 * u_y_3[0],
        }
        for f_name in SYMBOLIC_FORMALISMS_3:
            op_dict: dict[str, torch.Tensor] = {}
            for op_i, op_nm in enumerate(SYMBOLIC_AI_OPERATORS_8):
                z_sig = (canonical_z8[op_i : op_i + 1] @ chart_z).repeat(6, 1)
                x_conf = torch.randn((6, 4), generator=gen) @ u_x_4 * 0.95
                noise = torch.randn((6, d_w), generator=gen) * 0.04
                op_dict[op_nm] = z_sig + form_shifts[f_name].unsqueeze(0) + x_conf + noise
            states_by_form[f_name] = op_dict

        atlas_sp = mapper.fit_atlas(states_by_form, x_nuisance_dirs=u_x_4, y_nuisance_dirs=u_y_3)
        species_op_bases[sp_name] = atlas_sp.u_z_prose
        species_anchors[sp_name] = neutral_latents_48 @ chart_z + 0.03 * torch.randn((48, d_w), generator=gen)
        transfer_by_species[sp_name] = mapper.evaluate_cross_formalism_transfer(
            states_by_form, x_nuisance_dirs=u_x_4, y_nuisance_dirs=u_y_3
        )

    cross_species_rep = mapper.evaluate_cross_species_alignment(species_op_bases, species_anchors)

    # 2. Synthetic Cross-Science Z-Isomorphism Telescope (16 phenomena, heavy same-field X distraction)
    corpus_16 = build_cross_science_16_corpus()
    engine = CrossScienceAnalogyEngine()
    leak_audit = engine.verify_corpus_zero_jargon_leakage(corpus_16)

    d_sci = 128
    u_all_sci = symmetric_lowdin_orthonormalize(torch.randn((24, d_sci), generator=gen))
    u_laws_8 = u_all_sci[:8]       # 8 dynamical isomorphism operators in Z
    u_fields_8 = u_all_sci[8:16]   # 8 surface discipline X directions (confounding non-isomorphic pairs!)
    u_style_4 = u_all_sci[16:20]

    # Map surface disciplines so non-partner items share strong X field vectors (e.g., RC 0B & RLC 6B; Fluid 0A & Bore 7A)
    field_bucket = [0, 1, 2, 3, 4, 5, 6, 7, 4, 0, 5, 3, 7, 1, 0, 5]
    raw_x_embs: list[torch.Tensor] = []
    exec_z_embs: list[torch.Tensor] = []
    for idx_c, item in enumerate(corpus_16):
        p_id = int(item["pair_id"])
        f_id = field_bucket[idx_c]
        s_vec = 0.45 * u_style_4[idx_c % 4]
        raw_x_embs.append(1.65 * u_fields_8[f_id] + 0.32 * u_laws_8[p_id] + s_vec + 0.05 * torch.randn(d_sci, generator=gen))
        exec_z_embs.append(0.95 * u_fields_8[f_id] + 1.25 * u_laws_8[p_id] + s_vec + 0.05 * torch.randn(d_sci, generator=gen))

    isomorphism_rep = engine.discover_isomorphisms(
        raw_x_embeddings=torch.stack(raw_x_embs, dim=0),
        exec_z_embeddings=torch.stack(exec_z_embs, dim=0),
        corpus=corpus_16,
        domain_x_nuisance=u_fields_8 + 0.02 * torch.randn((8, d_sci), generator=gen),
        style_y_nuisance=u_style_4,
        symbolic_z_basis=u_laws_8,
    )

    # 3. Verify all 20 Kepler 10x-OOD laws vs Degree-2 Polynomial baseline + 16 ARC/CSP tasks
    kepler_20 = build_kepler_20_benchmark()
    gt_ood_r2s: list[float] = []
    poly2_ood_r2s: list[float] = []
    for klaw in kepler_20:
        ev = evaluate_kepler_symbolic_law(
            klaw["ground_truth_formula"], klaw["ood_points"], klaw["train_points"]
        )
        poly = fit_polynomial_degree2_baseline(klaw["train_points"], klaw["ood_points"])
        gt_ood_r2s.append(float(ev["r2_ood"]))
        poly2_ood_r2s.append(float(poly["r2_ood"]))

    arc_csp_16 = build_arc_csp_16_benchmark()
    arc_csp_gt_pass = sum(
        1 for t in arc_csp_16 if evaluate_arc_csp_task(t["ground_truth_solution"], t)["success"]
    )

    # 4. Verify SO(d) Geodesic norm preservation & det(R) = +1
    h_probe = torch.randn((4, 64), generator=gen) * 14.5
    u_target = F.normalize(torch.randn(64, generator=gen), dim=0)
    h_rot = geodesic_so_d_rotate(h_probe, u_target, theta_rad=0.35)
    norm_drift = float((h_rot.norm(dim=-1) - h_probe.norm(dim=-1)).abs().max().item())
    r_mat_64 = materialize_so_d_plane_matrix(h_probe[0], u_target, theta_rad=0.35)
    det_err = abs(float(torch.linalg.det(r_mat_64.double()).item()) - 1.0)

    return {
        "module": "plato_loop.symbolic_kepler",
        "wiki_release": "ECCS Wiki v4.0",
        "expedition": 54,
        "symbolic_ai_operators_8": list(SYMBOLIC_AI_OPERATORS_8),
        "formalisms_3": list(SYMBOLIC_FORMALISMS_3),
        "geodesic_basins_4": list(KEPLER_GEODESIC_BASINS_4),
        "so_d_geodesic_invariants": {
            "max_norm_preservation_drift": round(norm_drift, 9),
            "determinant_minus_one_abs_err": round(det_err, 9),
            "rmsnorm_attenuation_factor": 1.0,
        },
        "part_a_symbolic_abstraction_atlas": {
            "cross_formalism_transfer_by_species": transfer_by_species,
            "cross_species_holonomy": cross_species_rep,
        },
        "part_b_cross_science_z_isomorphism": {
            "corpus_zero_jargon_audit": leak_audit,
            "discovery_comparison": {
                "raw_x_top1_acc": isomorphism_rep["raw_x_embedding_cosine"]["top1_acc"],
                "raw_x_top2_acc": isomorphism_rep["raw_x_embedding_cosine"]["top2_acc"],
                "de_jargoned_z_top1_acc": isomorphism_rep["de_jargoned_z_abstraction_cosine"]["top1_acc"],
                "de_jargoned_z_top2_acc": isomorphism_rep["de_jargoned_z_abstraction_cosine"]["top2_acc"],
                "top1_gain": isomorphism_rep["top1_gain_over_raw_x"],
            },
        },
        "part_c_kepler_10x_ood_and_arc_csp": {
            "n_kepler_laws": len(kepler_20),
            "ground_truth_min_r2_ood": round(min(gt_ood_r2s), 6),
            "ground_truth_pass_rate": round(sum(1 for r in gt_ood_r2s if r >= 0.999) / len(gt_ood_r2s), 4),
            "poly_deg2_max_r2_ood": round(max(poly2_ood_r2s), 6),
            "poly_deg2_ood_pass_rate": round(sum(1 for r in poly2_ood_r2s if r >= 0.999) / len(poly2_ood_r2s), 4),
            "n_arc_csp_tasks": len(arc_csp_16),
            "arc_csp_ground_truth_passed": arc_csp_gt_pass,
        },
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cufflink-kepler",
        description="Neuro-Symbolic ECCS Atlas, Cross-Science Z-Isomorphism Telescope & Kepler 10x-OOD Law Evaluator.",
    )
    parser.add_argument(
        "--demo-synthetic",
        action="store_true",
        help="Run deterministic synthetic Neuro-Symbolic ECCS & Kepler 10x-OOD self-test and emit JSON.",
    )
    parser.add_argument(
        "--eval-law",
        type=str,
        default=None,
        help="Optional candidate mathematical formula to evaluate against a Kepler benchmark ID.",
    )
    parser.add_argument(
        "--law-id",
        type=str,
        default="kepler_01_parallel_harmonic",
        help="Kepler benchmark task ID when using --eval-law (default: kepler_01_parallel_harmonic).",
    )
    parser.add_argument(
        "--out",
        type=str,
        default=None,
        help="Optional file path to save full JSON output.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.eval_law is not None:
        bench = {b["id"]: b for b in build_kepler_20_benchmark()}
        if args.law_id not in bench:
            parser.error(f"Unknown --law-id '{args.law_id}'. Valid IDs: {sorted(bench.keys())}")
        item = bench[args.law_id]
        payload: dict[str, Any] = evaluate_kepler_symbolic_law(
            args.eval_law,
            ood_points=item["ood_points"],
            in_domain_points=item["train_points"],
        )
        payload["law_id"] = args.law_id
    elif args.demo_synthetic:
        payload = run_synthetic_kepler_demo()
    else:
        parser.error("Pass --demo-synthetic or --eval-law <formula>.")

    raw_json = json.dumps(payload, indent=2)
    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(raw_json + "\n", encoding="utf-8")
    print(raw_json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
