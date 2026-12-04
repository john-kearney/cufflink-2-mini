"""Portable Behavior Modules (.behavior) & Cross-Scale Scalpel Hook Engine.

Allows extracting a behavioral fix once on a small 3B 'scalpel' model (d=2048) and
snapping it onto much larger frozen architectures (e.g. 24B d=5120, 70B d=8192) during
live `model.generate()` inference with zero weight updates and zero extra prompt tokens.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator, Mapping, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from .keys import PlatonicKey, bisector_critical_scale, fit_procrustes_key
from .traits import gram_schmidt_columns


def get_decoder_layers(model: nn.Module) -> nn.ModuleList:
    """Locate standard decoder block list across Qwen, Mistral, Llama, Gemma, Pythia."""
    for path in ("model.layers", "transformer.h", "gpt_neox.layers", "layers"):
        cur: Any = model
        ok = True
        for part in path.split("."):
            if hasattr(cur, part):
                cur = getattr(cur, part)
            else:
                ok = False
                break
        if ok and isinstance(cur, nn.ModuleList):
            return cur
    raise AttributeError(f"Could not locate decoder ModuleList on {type(model).__name__}")


def depth_frac_to_layer_idx(num_layers: int, depth_frac: float) -> int:
    """Map proportional depth in (0, 1] to 0-based decoder layer index."""
    idx = int(round(depth_frac * num_layers)) - 1
    return max(0, min(num_layers - 1, idx))


@dataclass
class LayerTraitSlice:
    """Behavioral direction & principal subspace at a single proportional model depth."""

    depth_frac: float
    donor_layer_idx: int
    unit_direction_src: torch.Tensor   # [d_src] desired - undesired mean direction
    subspace_basis_src: torch.Tensor   # [d_src, m] top-m SVD directions of contrast diffs
    native_delta_rms: float            # Typical ||h_desired - h_undesired||_2 in donor


@dataclass
class PortableBehaviorModule:
    """Self-contained, cross-architecture `.behavior` module extracted on a reference model."""

    name: str
    description: str
    donor_model_id: str
    donor_hidden_size: int
    donor_num_layers: int
    slices: dict[float, LayerTraitSlice] = field(default_factory=dict)
    default_safety_margin: float = 1.35
    version: str = "1.0"

    @classmethod
    def extract(
        cls,
        name: str,
        description: str,
        donor_model_id: str,
        donor_num_layers: int,
        desired_by_frac: Mapping[float, torch.Tensor],
        undesired_by_frac: Mapping[float, torch.Tensor],
        subspace_rank: int = 4,
        safety_margin: float = 1.35,
    ) -> "PortableBehaviorModule":
        slices: dict[float, LayerTraitSlice] = {}
        d_src = 0
        for frac, h_des in desired_by_frac.items():
            h_und = undesired_by_frac[frac]
            diffs = h_des.float() - h_und.float()
            d_src = int(diffs.shape[-1])
            mean_diff = diffs.mean(dim=0)
            delta_rms = float(diffs.norm(dim=-1).mean().item())
            unit_dir = F.normalize(mean_diff, dim=-1).cpu()

            centered = diffs - mean_diff.unsqueeze(0)
            m = min(subspace_rank, diffs.shape[0], d_src)
            _, _, vt = torch.linalg.svd(diffs, full_matrices=False)
            basis = vt[:m].T.contiguous().cpu()  # [d_src, m]
            # Ensure column 0 aligns positively with mean desired shift
            if torch.dot(basis[:, 0], unit_dir).item() < 0:
                basis[:, 0] = -basis[:, 0]

            f_key = round(float(frac), 4)
            slices[f_key] = LayerTraitSlice(
                depth_frac=f_key,
                donor_layer_idx=depth_frac_to_layer_idx(donor_num_layers, f_key),
                unit_direction_src=unit_dir,
                subspace_basis_src=basis,
                native_delta_rms=delta_rms,
            )
        return cls(
            name=name,
            description=description,
            donor_model_id=donor_model_id,
            donor_hidden_size=d_src,
            donor_num_layers=donor_num_layers,
            slices=slices,
            default_safety_margin=safety_margin,
        )

    def compile_for_target(
        self,
        keys_by_frac: Mapping[float, PlatonicKey],
        target_num_layers: int,
        dose: float = 1.0,
        estimated_cross_cos: float = 0.35,
    ) -> dict[int, torch.Tensor]:
        """Compile per-layer target steering vectors distributed cleanly across matched depths."""
        active_fracs = [f for f in sorted(self.slices.keys()) if f in keys_by_frac]
        if not active_fracs:
            raise ValueError(f"No matching depth fractions between module {list(self.slices)} and keys {list(keys_by_frac)}")

        n_layers_active = len(active_fracs)
        compiled: dict[int, torch.Tensor] = {}
        for f in active_fracs:
            sl = self.slices[f]
            key = keys_by_frac[f]
            raw_rot = sl.unit_direction_src.to(key.W.device, dtype=key.W.dtype) @ key.W
            rot_unit = F.normalize(raw_rot, dim=-1)

            c_eff = max(estimated_cross_cos, key.heldout_cos * 0.45, 0.25)
            bis_amp = bisector_critical_scale(c_eff, safety_margin=self.default_safety_margin)
            rel_mag = sl.native_delta_rms / max(key.rms_src, 1e-6)
            # Distribute total dose across active layers to prevent single-layer norm distortion
            step_mag = (dose / n_layers_active) * bis_amp * rel_mag * key.rms_tgt
            l_tgt = depth_frac_to_layer_idx(target_num_layers, f)
            compiled[l_tgt] = (rot_unit * step_mag).detach()
        return compiled

    def rotated_unit_direction(self, frac: float, key: PlatonicKey) -> torch.Tensor:
        """Return pure unit-normalized rotated direction in target space (for alignment audits)."""
        sl = self.slices[round(float(frac), 4)]
        raw_rot = sl.unit_direction_src.to(key.W.device, dtype=key.W.dtype) @ key.W
        return F.normalize(raw_rot, dim=-1)

    def to_dict(self) -> dict[str, Any]:
        return {
            "format": "plato_portable_behavior_v1",
            "version": self.version,
            "name": self.name,
            "description": self.description,
            "donor_model_id": self.donor_model_id,
            "donor_hidden_size": self.donor_hidden_size,
            "donor_num_layers": self.donor_num_layers,
            "default_safety_margin": self.default_safety_margin,
            "slices": {
                f: {
                    "depth_frac": sl.depth_frac,
                    "donor_layer_idx": sl.donor_layer_idx,
                    "unit_direction_src": sl.unit_direction_src.cpu(),
                    "subspace_basis_src": sl.subspace_basis_src.cpu(),
                    "native_delta_rms": sl.native_delta_rms,
                }
                for f, sl in self.slices.items()
            },
        }

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.to_dict(), p)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "PortableBehaviorModule":
        slices: dict[float, LayerTraitSlice] = {}
        for f_raw, sdict in data["slices"].items():
            f = round(float(f_raw), 4)
            slices[f] = LayerTraitSlice(
                depth_frac=f,
                donor_layer_idx=int(sdict["donor_layer_idx"]),
                unit_direction_src=sdict["unit_direction_src"],
                subspace_basis_src=sdict["subspace_basis_src"],
                native_delta_rms=float(sdict["native_delta_rms"]),
            )
        return cls(
            name=str(data["name"]),
            description=str(data["description"]),
            donor_model_id=str(data["donor_model_id"]),
            donor_hidden_size=int(data["donor_hidden_size"]),
            donor_num_layers=int(data["donor_num_layers"]),
            slices=slices,
            default_safety_margin=float(data.get("default_safety_margin", 1.35)),
            version=str(data.get("version", "1.0")),
        )

    @classmethod
    def load(cls, path: str | Path, map_location: str = "cpu") -> "PortableBehaviorModule":
        data = torch.load(path, map_location=map_location, weights_only=True)
        return cls.from_dict(data)


def compose_compiled_behaviors(
    compiled_list: Sequence[Mapping[int, torch.Tensor]],
) -> dict[int, torch.Tensor]:
    """Combine multiple compiled behavior modules per layer with Gram-Schmidt orthogonalization."""
    all_layers = sorted({l for comp in compiled_list for l in comp.keys()})
    merged: dict[int, torch.Tensor] = {}
    for l_idx in all_layers:
        vecs = [comp[l_idx] for comp in compiled_list if l_idx in comp]
        if len(vecs) == 1:
            merged[l_idx] = vecs[0]
            continue
        mags = [float(v.float().norm().item()) for v in vecs]
        ortho_units = gram_schmidt_columns(vecs)
        total = torch.zeros_like(vecs[0], dtype=torch.float32)
        for u, m in zip(ortho_units, mags):
            total = total + u.to(total.device) * m
        merged[l_idx] = total.to(vecs[0].dtype)
    return merged


class BehaviorPatchHandle:
    """Manages KV-cache-safe forward hooks on a frozen recipient LLM during `generate()`."""

    def __init__(
        self,
        model: nn.Module,
        layer_vectors: Mapping[int, torch.Tensor],
        prefill_tail_tokens: int = 2,
        decode_horizon: int = 32,
        decode_decay: float = 0.94,
    ) -> None:
        self.handles: list[Any] = []
        self.decode_step_counts: dict[int, int] = {int(l): 0 for l in layer_vectors}
        layers = get_decoder_layers(model)

        for l_idx, vec in layer_vectors.items():
            v_cached = vec.detach()

            def _make_hook(layer_id: int, steer_vec: torch.Tensor):
                def _hook(_module: nn.Module, _inputs: Any, output: Any) -> Any:
                    if isinstance(output, tuple):
                        h = output[0]
                        rest = output[1:]
                    else:
                        h = output
                        rest = None

                    if not isinstance(h, torch.Tensor) or h.ndim != 3:
                        return output

                    seq_len = h.shape[1]
                    v = steer_vec.to(device=h.device, dtype=h.dtype)
                    h_mod = h.clone()

                    if seq_len > 1:
                        # Prefill: reset decode counter; steer only final decision token(s) so KV entities stay intact
                        self.decode_step_counts[layer_id] = 0
                        tail = min(prefill_tail_tokens, seq_len)
                        h_mod[:, -tail:, :] = h_mod[:, -tail:, :] + v
                    else:
                        # Cached decode step: gently tapered steering across early response horizon
                        step = self.decode_step_counts[layer_id]
                        self.decode_step_counts[layer_id] = step + 1
                        if step < decode_horizon:
                            weight = float(decode_decay ** step)
                            h_mod[:, -1:, :] = h_mod[:, -1:, :] + (v * weight)

                    if rest is not None:
                        return (h_mod, *rest)
                    return h_mod

                return _hook

            self.handles.append(layers[int(l_idx)].register_forward_hook(_make_hook(int(l_idx), v_cached)))

    def remove(self) -> None:
        for h in self.handles:
            h.remove()
        self.handles.clear()


@contextmanager
def attach_portable_behaviors(
    model: nn.Module,
    layer_vectors: Mapping[int, torch.Tensor],
    prefill_tail_tokens: int = 2,
    decode_horizon: int = 32,
    decode_decay: float = 0.94,
) -> Iterator[BehaviorPatchHandle]:
    """Context manager to snap compiled behavior module(s) onto any frozen CausalLM."""
    handle = BehaviorPatchHandle(
        model=model,
        layer_vectors=layer_vectors,
        prefill_tail_tokens=prefill_tail_tokens,
        decode_horizon=decode_horizon,
        decode_decay=decode_decay,
    )
    try:
        yield handle
    finally:
        handle.remove()
