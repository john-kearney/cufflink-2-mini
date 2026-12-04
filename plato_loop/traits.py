"""Transferable Model Quality Cartridges (.key): Zero-Token Behavioral & Trait Patching."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import torch
import torch.nn.functional as F

from .keys import PlatonicKey, bisector_critical_scale


def gram_schmidt_columns(vectors: Sequence[torch.Tensor]) -> list[torch.Tensor]:
    """Orthonormalize a list of 1D trait directions so multi-trait patches don't interfere."""
    ortho: list[torch.Tensor] = []
    for v in vectors:
        u = v.float().clone()
        for prev in ortho:
            u = u - torch.dot(u, prev) * prev
        norm = u.norm().clamp_min(1e-8)
        ortho.append(u / norm)
    return ortho


@dataclass
class TraitCartridge:
    """Model-agnostic behavioral trait vector(s) extracted once and portable via WorkspaceKey.

    Examples of high-utility zero-token traits:
      - `anti_sycophancy`: h(clean_objective_eval) - h(sycophantic_hint_following)
      - `false_premise_skepticism`: h(skeptical_correction) - h(confident_hallucination)
      - `concise_precision`: h(direct_expert_answer) - h(hedging_fluff_answer)
    """

    name: str
    donor_model_id: str
    donor_layer: int
    unit_direction_src: torch.Tensor   # [d_src] unit direction in donor workspace
    native_delta_rms: float            # Typical ||h_good - h_bad||_2 in donor space
    default_safety_margin: float = 1.35

    def compile_for_recipient(
        self,
        workspace_key: PlatonicKey,
        estimated_cross_cos: float = 0.35,
        dose: float = 1.0,
    ) -> torch.Tensor:
        """Rotate donor trait into recipient model space with Bisector norm compensation."""
        raw_rot = self.unit_direction_src.to(workspace_key.W.device, dtype=workspace_key.W.dtype) @ workspace_key.W
        rot_unit = F.normalize(raw_rot, dim=-1)
        bisector_amp = bisector_critical_scale(estimated_cross_cos, safety_margin=self.default_safety_margin)
        # Scale proportional to recipient workspace RMS and donor relative offset ratio
        rel_mag = self.native_delta_rms / max(workspace_key.rms_src, 1e-6)
        step_mag = dose * bisector_amp * rel_mag * workspace_key.rms_tgt
        return rot_unit * step_mag

    @staticmethod
    def apply_steering(hidden_state: torch.Tensor, recipient_vec: torch.Tensor, pos: int = -1) -> torch.Tensor:
        """Add compiled zero-token trait vector at token position `pos` (default final token)."""
        out = hidden_state.clone()
        v = recipient_vec.to(device=out.device, dtype=out.dtype)
        if out.ndim == 3:
            out[:, pos, :] = out[:, pos, :] + v
        elif out.ndim == 2:
            out[:, :] = out[:, :] + v
        else:
            raise ValueError(f"Expected 2D or 3D hidden_state, got {out.shape}")
        return out

    @staticmethod
    def scrub_subspace(hidden_state: torch.Tensor, unwanted_vec: torch.Tensor, strength: float = 1.0) -> torch.Tensor:
        """Project out an unwanted trait direction (e.g. sycophantic hint susceptibility) across tokens."""
        u = F.normalize(unwanted_vec.float(), dim=-1).to(device=hidden_state.device, dtype=hidden_state.dtype)
        proj = (hidden_state @ u).unsqueeze(-1) * u
        return hidden_state - strength * proj

    @classmethod
    def extract_from_contrast_pairs(
        cls,
        name: str,
        donor_model_id: str,
        donor_layer: int,
        H_desired: torch.Tensor,
        H_undesired: torch.Tensor,
        safety_margin: float = 1.35,
    ) -> "TraitCartridge":
        """Extract a clean contrastive trait vector from paired [N, d_src] states."""
        diffs = H_desired.float() - H_undesired.float()
        mean_diff = diffs.mean(dim=0)
        delta_rms = float(diffs.norm(dim=-1).mean().item())
        unit_dir = F.normalize(mean_diff, dim=-1)
        return cls(
            name=name,
            donor_model_id=donor_model_id,
            donor_layer=donor_layer,
            unit_direction_src=unit_dir,
            native_delta_rms=delta_rms,
            default_safety_margin=safety_margin,
        )

    def save(self, path: str | Path) -> None:
        torch.save(
            {
                "name": self.name,
                "donor_model_id": self.donor_model_id,
                "donor_layer": self.donor_layer,
                "unit_direction_src": self.unit_direction_src.cpu(),
                "native_delta_rms": self.native_delta_rms,
                "default_safety_margin": self.default_safety_margin,
            },
            path,
        )

    @classmethod
    def load(cls, path: str | Path, map_location: str = "cpu") -> "TraitCartridge":
        return cls(**torch.load(path, map_location=map_location, weights_only=True))
