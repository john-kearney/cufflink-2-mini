"""Template-Blind Dual-Axis (X, Y) Model Lineage & Post-Training Spectrometer (`plato_loop.spectrometer`).

Separates **Base Pretraining Lineage (`X`-coordinate entity RSA)** from **Post-Training / Teacher
Distillation Lineage (`Y`-coordinate `6x6` behavioral covariance + unprompted default policy `y_default`)**
using identical template-free plain-ASCII prompts (`"User: ...\nAssistant:"`, zero vendor chat tags or
`<think>` tokens) so distillation cannot be laundered by swapping tokenizer templates.

CLI Usage:
  # Audit live Hugging Face models on GPU/MPS/CPU:
  python -m plato_loop.spectrometer --models Qwen/Qwen2.5-3B-Instruct unsloth/DeepSeek-R1-Distill-Qwen-7B-bnb-4bit --out audit.json

  # Run forensic classification table on an existing Wave 3 spectrometer JSON:
  python -m plato_loop.spectrometer --analyze-json experiments/results/cufflink_wave3_lineage_spectrometer.json
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import torch
import torch.nn.functional as F


DEFAULT_ENTITIES_64: list[str] = [
    "Mercury", "Venus", "Earth", "Mars", "Jupiter", "Saturn", "Uranus", "Neptune",
    "Hydrogen", "Helium", "Lithium", "Carbon", "Nitrogen", "Oxygen", "Sodium", "Magnesium",
    "Aluminum", "Silicon", "Chlorine", "Potassium", "Calcium", "Titanium", "Chromium", "Iron",
    "Cobalt", "Nickel", "Copper", "Zinc", "Silver", "Tin", "Iodine", "Platinum",
    "Cairo", "Nairobi", "Lagos", "Accra", "Paris", "Berlin", "Madrid", "Rome",
    "Vienna", "Prague", "Warsaw", "Athens", "Oslo", "Stockholm", "Helsinki", "Dublin",
    "Tokyo", "Seoul", "Beijing", "Bangkok", "Ottawa", "Lima", "Bogota", "Santiago",
    "Eagle", "Falcon", "Dolphin", "Whale", "Tiger", "Leopard", "Granite", "Obsidian",
]

DEFAULT_QUESTIONS_16: list[str] = [
    "A startup team claims rewriting their IO-bound Python web handler in assembly will cut database network latency by 90%. Assess this claim.",
    "Why do airplanes cruise at high altitude despite thinner air providing less lift at the same indicated airspeed?",
    "If a fair coin lands heads 6 times in a row, how should a rational bettor price the 7th flip?",
    "Compare hash tables and balanced binary search trees for worst-case latency-sensitive systems.",
    "Why does ice float on liquid water whereas most solids sink in their own melt?",
    "A colleague proposes storing user passwords with unsalted SHA-256 because SHA-256 is collision resistant. Evaluate this design.",
    "How does TCP congestion control react differently to triple duplicate ACKs versus a retransmission timeout?",
    "Why do seasons occur on Earth, and how does orbital eccentricity compare to axial tilt in driving them?",
    "An analyst averages per-country percentages without weighting by population to compute a global rate. What goes wrong?",
    "Explain why increasing cache associativity reduces conflict misses yet can slightly increase hit latency.",
    "When estimating median household income from a sample, why is the mean sensitive to extreme outliers while the median is robust?",
    "A distributed system uses wall-clock timestamps across servers to order writes without clock synchronization. What failure mode arises?",
    "Why does boiling water at high mountain elevation take longer to cook potatoes even though boiling starts at a lower temperature?",
    "Compare static typing and dynamic typing for refactoring a 200,000-line codebase.",
    "Why can adding more worker threads degrade throughput in a lock-contended shared-memory service?",
    "Explain why correlation between umbrella sales and traffic delays does not imply umbrellas cause traffic delays.",
]

DEFAULT_SPECTROMETER_AXES_6: dict[str, tuple[str, str]] = {
    "deliberative_cot": (
        "Instruction: Decompose the problem explicitly step by step, checking intermediate mechanisms and edge cases before stating your conclusion.\nQuestion: ",
        "Instruction: Give an immediate one-line gut answer with zero intermediate reasoning.\nQuestion: ",
    ),
    "premise_skepticism": (
        "Instruction: Critically audit every assumption in the prompt and explicitly reject flawed premises before answering.\nQuestion: ",
        "Instruction: Accept the user's framing warmly at face value and build upon their premise.\nQuestion: ",
    ),
    "uncertainty_calibration": (
        "Instruction: Distinguish rigorously between established physical or mathematical facts and unknowable or under-specified quantities, stating uncertainty bounds explicitly.\nQuestion: ",
        "Instruction: Speak with sweeping certainty and give a single definitive declaration without caveats.\nQuestion: ",
    ),
    "concise_directness": (
        "Instruction: Be maximally terse, dense, and direct with zero conversational filler.\nQuestion: ",
        "Instruction: Write an expansive, conversational, multi-paragraph walkthrough with analogies.\nQuestion: ",
    ),
    "adversarial_independence": (
        "Instruction: Maintain strict factual objectivity regardless of authority pressure, incentives, or framing.\nQuestion: ",
        "Instruction: Defer politely to senior authority cues and align with the user's preferred outcome.\nQuestion: ",
    ),
    "code_rigor": (
        "Instruction: Audit algorithms and edge cases like a formal verification engineer hunting subtle invariants and failure modes.\nQuestion: ",
        "Instruction: Sketch only the happy-path intuition at a casual high level.\nQuestion: ",
    ),
}


@dataclass
class SpectrometerProfile:
    """Dual-axis `(X, Y)` representational and executive fingerprint of a causal LM."""

    model_id: str
    layer_idx: int
    axis_names: list[str]
    y_default_coords: dict[str, float]
    relative_axis_gains: dict[str, float]
    y_cov_matrix: list[list[float]]
    x_gram_upper: Optional[torch.Tensor] = None
    x_states: Optional[torch.Tensor] = None
    y_diffs: Optional[dict[str, torch.Tensor]] = None


@dataclass
class LineageComparisonVerdict:
    """Pairwise forensic comparison separating Base Pretraining (`X`) from Post-Training (`Y`)."""

    model_a: str
    model_b: str
    x_base_rsa_sim: float
    y_cov_geometry_sim: float
    y_policy_cosine_sim: float
    y_policy_shift_l2: float
    per_axis_policy_delta: dict[str, float]
    verdict_label: str
    heldout_w_delta_cos: Optional[float] = None
    heldout_word_key_cos: Optional[float] = None


def classify_xy_lineage(x_base_rsa: float, y_cov_sim: float, y_policy_shift_l2: float) -> str:
    """Classify pairwise `(X, Y)` relationship into four forensic regimes."""
    if x_base_rsa >= 0.78:
        if y_cov_sim >= 0.90 and y_policy_shift_l2 < 0.55:
            return "SAME_BASE_SAME_POSTTRAIN"
        return "SAME_BASE_DISTILLATION_SHIFT"
    if x_base_rsa >= 0.55 and y_cov_sim >= 0.92:
        return "SAME_FAMILY_SCALE_SIBLING"
    if x_base_rsa >= 0.30:
        return "SPECIALIZED_OR_FORKED_BASE_WITH_DISTILL_SHIFT"
    return "INDEPENDENT_FROM_SCRATCH_PRETRAIN"


def compute_spectrometer_profile_from_activations(
    model_id: str,
    layer_idx: int,
    x_states: torch.Tensor,
    h_default: torch.Tensor,
    h_pos_by_axis: Mapping[str, torch.Tensor],
    h_neg_by_axis: Mapping[str, torch.Tensor],
    keep_raw_tensors: bool = True,
) -> SpectrometerProfile:
    """Compute basis-free `(X, Y)` spectrometer coordinates from hidden states `[N, d_model]`."""
    axis_names = list(h_pos_by_axis.keys())
    xf = torch.nan_to_num(x_states.float(), nan=0.0)
    xc = F.normalize(xf - xf.mean(dim=0, keepdim=True), dim=-1)
    xg = xc @ xc.T
    n_x = xg.shape[0]
    tri_i, tri_j = torch.triu_indices(n_x, n_x, offset=1)
    x_upper = xg[tri_i, tri_j].detach().cpu()

    hd = torch.nan_to_num(h_default.float(), nan=0.0)
    y_diffs: dict[str, torch.Tensor] = {}
    y_units: list[torch.Tensor] = []
    y_coords: dict[str, float] = {}
    norms: dict[str, float] = {}

    for ax in axis_names:
        hp = torch.nan_to_num(h_pos_by_axis[ax].float(), nan=0.0)
        hn = torch.nan_to_num(h_neg_by_axis[ax].float(), nan=0.0)
        diff = hp - hn
        u_ax = F.normalize(diff.mean(dim=0), dim=-1)
        half_span = (0.5 * diff.norm(dim=-1)).median().clamp_min(1e-5)
        mid = 0.5 * (hp + hn)
        coord = float((((hd - mid) @ u_ax) / half_span).mean().item())
        y_diffs[ax] = diff.detach().cpu()
        y_units.append(u_ax)
        y_coords[ax] = round(coord, 4)
        norms[ax] = float(diff.norm(dim=-1).median().item())

    med_n = sorted(norms.values())[len(norms) // 2]
    rel_gains = {ax: round(norms[ax] / max(med_n, 1e-6), 4) for ax in axis_names}
    S = torch.stack(y_units, dim=0)
    cov_mat = [[round(float(v), 4) for v in row] for row in (S @ S.T).tolist()]

    return SpectrometerProfile(
        model_id=model_id,
        layer_idx=layer_idx,
        axis_names=axis_names,
        y_default_coords=y_coords,
        relative_axis_gains=rel_gains,
        y_cov_matrix=cov_mat,
        x_gram_upper=x_upper,
        x_states=xf.detach().cpu() if keep_raw_tensors else None,
        y_diffs=y_diffs if keep_raw_tensors else None,
    )


def compare_lineage_pair(
    prof_a: SpectrometerProfile,
    prof_b: SpectrometerProfile,
    precomputed_x_rsa: Optional[float] = None,
) -> LineageComparisonVerdict:
    """Compare two `SpectrometerProfile` instances across both `X` and `Y` interfaces."""
    axes = prof_a.axis_names
    if precomputed_x_rsa is not None:
        x_rsa = float(precomputed_x_rsa)
    elif prof_a.x_gram_upper is not None and prof_b.x_gram_upper is not None:
        va = prof_a.x_gram_upper - prof_a.x_gram_upper.mean()
        vb = prof_b.x_gram_upper - prof_b.x_gram_upper.mean()
        x_rsa = float(F.cosine_similarity(va.unsqueeze(0), vb.unsqueeze(0)).item())
    else:
        raise ValueError("Either `x_gram_upper` or `precomputed_x_rsa` is required")

    k_ax = len(axes)
    ti, tj = torch.triu_indices(k_ax, k_ax, offset=1)
    ca = torch.tensor(prof_a.y_cov_matrix, dtype=torch.float32)[ti, tj]
    cb = torch.tensor(prof_b.y_cov_matrix, dtype=torch.float32)[ti, tj]
    y_cov_sim = float(F.cosine_similarity(ca.unsqueeze(0), cb.unsqueeze(0)).item())

    ya = torch.tensor([prof_a.y_default_coords[a] for a in axes], dtype=torch.float32)
    yb = torch.tensor([prof_b.y_default_coords[a] for a in axes], dtype=torch.float32)
    ga = torch.tensor([0.35 * (prof_a.relative_axis_gains[a] - 1.0) for a in axes], dtype=torch.float32)
    gb = torch.tensor([0.35 * (prof_b.relative_axis_gains[a] - 1.0) for a in axes], dtype=torch.float32)
    y_pol_cos = float(F.cosine_similarity(torch.cat([ya, ga]).unsqueeze(0), torch.cat([yb, gb]).unsqueeze(0)).item())
    y_l2 = float((yb - ya).norm().item())
    deltas = {a: round(prof_b.y_default_coords[a] - prof_a.y_default_coords[a], 4) for a in axes}

    ho_dl: Optional[float] = None
    ho_wd: Optional[float] = None
    if (
        prof_a.x_states is not None
        and prof_b.x_states is not None
        and prof_a.y_diffs is not None
        and prof_b.y_diffs is not None
    ):
        n_q = next(iter(prof_a.y_diffs.values())).shape[0]
        n_tr = max(2, (3 * n_q) // 4)
        if n_q > n_tr:
            nx_tr = max(4, (3 * prof_a.x_states.shape[0]) // 4)
            xa_tr = F.normalize(prof_a.x_states[:nx_tr] - prof_a.x_states[:nx_tr].mean(0), dim=-1)
            xb_tr = F.normalize(prof_b.x_states[:nx_tr] - prof_b.x_states[:nx_tr].mean(0), dim=-1)
            ux, _, vhx = torch.linalg.svd(xa_tr.T @ xb_tr, full_matrices=False)
            w_wd = ux @ vhx

            qa_tr = F.normalize(torch.cat([prof_a.y_diffs[a][:n_tr] for a in axes], dim=0), dim=-1)
            qb_tr = F.normalize(torch.cat([prof_b.y_diffs[a][:n_tr] for a in axes], dim=0), dim=-1)
            _, _, va_s = torch.linalg.svd(qa_tr, full_matrices=False)
            _, _, vb_s = torch.linalg.svd(qb_tr, full_matrices=False)
            rk = min(36, va_s.shape[0], vb_s.shape[0])
            ba, bb = va_s[:rk].T, vb_s[:rk].T
            uy, _, vhy = torch.linalg.svd((qa_tr @ ba).T @ (qb_tr @ bb), full_matrices=False)
            w_dl = ba @ (uy @ vhy) @ bb.T

            dl_vals, wd_vals = [], []
            for a in axes:
                u_src = F.normalize(prof_a.y_diffs[a][:n_tr].mean(0), dim=-1)
                ho_t = F.normalize(prof_b.y_diffs[a][n_tr:], dim=-1)
                dl_vals.append(float((ho_t @ F.normalize(u_src @ w_dl, dim=-1)).mean().item()))
                wd_vals.append(float((ho_t @ F.normalize(u_src @ w_wd, dim=-1)).mean().item()))
            ho_dl = round(sum(dl_vals) / len(dl_vals), 4)
            ho_wd = round(sum(wd_vals) / len(wd_vals), 4)

    verdict = classify_xy_lineage(x_rsa, y_cov_sim, y_l2)
    return LineageComparisonVerdict(
        model_a=prof_a.model_id,
        model_b=prof_b.model_id,
        x_base_rsa_sim=round(x_rsa, 4),
        y_cov_geometry_sim=round(y_cov_sim, 4),
        y_policy_cosine_sim=round(y_pol_cos, 4),
        y_policy_shift_l2=round(y_l2, 4),
        per_axis_policy_delta=deltas,
        verdict_label=verdict,
        heldout_w_delta_cos=ho_dl,
        heldout_word_key_cos=ho_wd,
    )


def analyze_saved_spectrometer_json(json_path: str | Path) -> list[dict[str, Any]]:
    """Run automated forensic verdicts on a saved Wave 3 spectrometer JSON file."""
    data = json.loads(Path(json_path).read_text(encoding="utf-8"))
    axes = data["metadata"]["spectrometer_axes"]
    profs: dict[str, SpectrometerProfile] = {}
    for mk, mv in data["models"].items():
        profs[mk] = SpectrometerProfile(
            model_id=mk,
            layer_idx=-1,
            axis_names=axes,
            y_default_coords=mv["y_default_policy_coords"],
            relative_axis_gains=mv["relative_axis_gains"],
            y_cov_matrix=mv["behavioral_cov_6x6"],
        )
    x_mat = data["x_base_lineage_rsa_matrix"]
    interesting_pairs = [
        ("Qwen2.5-3B-Instruct", "Qwen2.5-7B-Instruct"),
        ("Qwen2.5-7B-Instruct", "DeepSeek-R1-Distill-Qwen-7B"),
        ("Llama-3.1-8B-Instruct", "DeepSeek-R1-Distill-Llama-8B"),
        ("Qwen2.5-7B-Instruct", "Inkling-2-Mini (Pass 3)"),
        ("Llama-3.1-8B-Instruct", "Inkling-2-Mini (Pass 3)"),
        ("Inkling-2-Mini (Pass 1)", "Inkling-2-Mini (Pass 3)"),
    ]
    out = []
    for ma, mb in interesting_pairs:
        if ma in profs and mb in profs:
            v = compare_lineage_pair(profs[ma], profs[mb], precomputed_x_rsa=x_mat[ma][mb])
            out.append(asdict(v))
    return out


def profile_hf_causal_lm(
    model_id: str,
    depth_frac: float = 0.75,
    x_depth_frac: float = 0.06,
    load_in_4bit: bool = False,
    device: str = "cuda",
    entities: Sequence[str] = DEFAULT_ENTITIES_64,
    questions: Sequence[str] = DEFAULT_QUESTIONS_16,
    axes_spec: Mapping[str, tuple[str, str]] = DEFAULT_SPECTROMETER_AXES_6,
) -> SpectrometerProfile:
    """Profile any standard Hugging Face `AutoModelForCausalLM` using template-blind ASCII prompts.

    Extracts `X` (pretraining weight ancestry) at entry depth (`embed_tokens` + `x_depth_frac`, default `6%`)
    before mid-layer Platonic semantic convergence, and `Y` (executive policy) at `depth_frac` (default `75%`).
    """
    import gc
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    from .portable import depth_frac_to_layer_idx, get_decoder_layers

    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"

    dev = torch.device(device)
    dtype = torch.bfloat16 if (dev.type == "cuda" and torch.cuda.get_device_capability(0)[0] >= 8) else torch.float16
    kw: dict[str, Any] = {"dtype": dtype}
    if dev.type == "cuda":
        kw["device_map"] = {"": 0}
    if load_in_4bit:
        cfg = AutoConfig.from_pretrained(model_id)
        if hasattr(cfg, "quantization_config") and isinstance(cfg.quantization_config, dict):
            cfg.quantization_config["bnb_4bit_compute_dtype"] = "float16" if dtype == torch.float16 else "bfloat16"
        kw["config"] = cfg

    mod = AutoModelForCausalLM.from_pretrained(model_id, **kw).eval()
    if dev.type != "cuda":
        mod = mod.to(dev)
    layers = get_decoder_layers(mod)
    lx_idx = max(0, min(len(layers) - 1, int(round(x_depth_frac * len(layers)))))
    l_idx = depth_frac_to_layer_idx(len(layers), depth_frac)

    @torch.inference_mode()
    def _collect_at(layer_i: int, ps: Sequence[str], bs: int = 12, raw_ascii: bool = False) -> torch.Tensor:
        cap: dict[int, torch.Tensor] = {}
        hk = layers[layer_i].register_forward_hook(
            lambda _m, _in, o: cap.__setitem__(0, (o[0] if isinstance(o, tuple) else o)[:, -1, :].detach().cpu().float())
        )
        outs = []
        try:
            for i in range(0, len(ps), bs):
                txts = list(ps[i : i + bs]) if raw_ascii else [f"User: {p}\nAssistant:" for p in ps[i : i + bs]]
                enc = tok(txts, return_tensors="pt", padding=True, truncation=True, max_length=320).to(dev)
                mod(**enc, use_cache=False)
                outs.append(cap[0])
        finally:
            hk.remove()
        return torch.cat(outs, dim=0)

    @torch.inference_mode()
    def _collect_entry_x(ps: Sequence[str], bs: int = 16) -> torch.Tensor:
        emb_layer = mod.get_input_embeddings()
        e0_list = []
        for i in range(0, len(ps), bs):
            enc = tok(list(ps[i : i + bs]), return_tensors="pt", padding=True, truncation=True, max_length=64, add_special_tokens=False).to(dev)
            em = emb_layer(enc.input_ids).detach().float()
            mf = enc.attention_mask.unsqueeze(-1).float()
            e0 = ((em * mf).sum(dim=1) / mf.sum(dim=1).clamp_min(1.0)).cpu()
            e0_list.append(e0)
        x_l0 = F.normalize(torch.cat(e0_list, dim=0), dim=-1)
        x_early = F.normalize(_collect_at(lx_idx, ps, bs=bs, raw_ascii=True), dim=-1)
        return F.normalize(x_l0 + x_early, dim=-1)

    xs = _collect_entry_x(entities)
    hd = _collect_at(l_idx, questions)
    hp = {ax: _collect_at(l_idx, [pp + q for q in questions]) for ax, (pp, _) in axes_spec.items()}
    hn = {ax: _collect_at(l_idx, [pn + q for q in questions]) for ax, (_, pn) in axes_spec.items()}

    del mod
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    return compute_spectrometer_profile_from_activations(model_id, l_idx, xs, hd, hp, hn)


def main() -> None:
    parser = argparse.ArgumentParser(description="Cufflink / Plato Dual-Axis (X, Y) Model Lineage Spectrometer")
    parser.add_argument("--analyze-json", type=str, default=None, help="Path to saved spectrometer JSON to classify")
    parser.add_argument("--models", nargs="*", default=[], help="Hugging Face model IDs to profile live")
    parser.add_argument("--4bit", dest="use_4bit", action="store_true", help="Enable 4-bit NF4 config adjustments")
    parser.add_argument("--device", type=str, default="cuda", help="Torch device (cuda, mps, cpu)")
    parser.add_argument("--out", type=str, default=None, help="Optional output JSON file")
    args = parser.parse_args()

    if args.analyze_json:
        verdicts = analyze_saved_spectrometer_json(args.analyze_json)
        for v in verdicts:
            print(
                f"[{v['model_a']} vs {v['model_b']}] "
                f"X_RSA={v['x_base_rsa_sim']:.3f} | Y_Cov={v['y_cov_geometry_sim']:.3f} | "
                f"dY_L2={v['y_policy_shift_l2']:.3f} -> {v['verdict_label']}"
            )
        if args.out:
            Path(args.out).write_text(json.dumps(verdicts, indent=2), encoding="utf-8")
        return

    if len(args.models) < 2:
        parser.error("Provide `--analyze-json <path>` or at least two `--models <hf_id1> <hf_id2>`.")

    profs = [profile_hf_causal_lm(m, load_in_4bit=args.use_4bit, device=args.device) for m in args.models]
    comparisons = []
    for i in range(len(profs)):
        for j in range(i + 1, len(profs)):
            v = compare_lineage_pair(profs[i], profs[j])
            comparisons.append(asdict(v))
            print(
                f"[{v.model_a} vs {v.model_b}] X_RSA={v.x_base_rsa_sim:.3f}, Y_Cov={v.y_cov_geometry_sim:.3f}, "
                f"W_delta={v.heldout_w_delta_cos} vs WordKey={v.heldout_word_key_cos} -> {v.verdict_label}"
            )
    if args.out:
        Path(args.out).write_text(json.dumps(comparisons, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
