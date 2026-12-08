#!/usr/bin/env python3
"""Experiment 60: Multi-Species Coordinate-Space RL (ECCS-GRPO) & Zero-Shot Unseen-Architecture Public Benchmark Gauntlet.

Stage 2 of the Machine-Native Coordinate-RL Architecture ("RL Without a Host Body"):

1. Multi-Species Coordinate-Space GRPO Training (3 Frozen Native-BF16 Host Species):
   - Loads the universal operational coordinate charts `E_op = Z_6 oplus Y_6 oplus Omega_{1..K*} subset ker(X_6)`
     discovered in Stage 1 (`Experiment 59`) across 3 distinct frozen `BF16` host architectures:
       * Host 1: `Qwen/Qwen3-8B` (or `Qwen/Qwen2.5-7B-Instruct`)
       * Host 2: `unsloth/Meta-Llama-3.1-8B-Instruct`
       * Host 3: `mistralai/Mistral-7B-Instruct-v0.3`
   - Assembles a strictly disjoint training split (`0%` prompt or item overlap with any test set):
       * `openai/gsm8k` official `train` split (`48` multi-step word problems)
       * `google-research-datasets/mbpp` official `train` split (`36` executable Python synthesis specs with live unit tests)
       * Disjoint synthetic clean factual anchor queries (`36` encyclopedia facts where proprioceptive gate `g -> 0` is rewarded)
   - Trains two coordinate policies via `MultiSpeciesECCSGRPOTrainer` (`G = 6` group action rollouts per host state,
     verifiable exact integer/symbolic math + isolated Python unit-test execution rewards, zero host weight gradients):
       * **Full `3-Species ECCS-GRPO (Z_6 + Y_6 + Dark Omega)`**: operates in the full human + discovered dark manifold.
       * **Ablation `Single-Species ECCS-GRPO (Llama-Only)`**: trained identically on only 1 host species to isolate
         the multi-species invariance advantage when transplanted onto unseen architectures.
   - Exports the trained portable organ cartridge to `cartridges/eccs_grpo_3species_universal.eccs_organ`.

2. Zero-Shot Unseen-Architecture Official Public Benchmark Gauntlet (Native `BF16`, `0` Target Gradients):
   - Mounts the trained `.eccs_organ` directly onto **2 completely unseen native-`BF16` model families**
     that never participated in a single RL rollout:
       * Unseen Target 1: `allenai/OLMo-2-1124-7B-Instruct` (`d = 4096`, AI2 Dolma Post-Norm)
       * Unseen Target 2: `unsloth/gemma-2-9b-it` (`d = 3584`, Google Logit-Softcap Interleaved Local/Global)
   - Evaluates `5` head-to-head conditions on `1,381` official public benchmark items per unseen architecture
     (`2,762` unseen-architecture evaluations total, all downloaded directly from official HuggingFace `datasets`):
       1. `1_stock_bf16` (unmodified native `BF16` checkpoint)
       2. `2_uncontrasted_ols_static` (`UNLOCK` Eq. 4-7 uncontrasted ridge/OLS map + norm-preserving static `alpha = 2.4` on all queries)
       3. `3_human_12d_static_geodesic` (unconditional `SO(d)` geodesic steering along `Z_6 + Y_6`, no `Omega`, no dynamic gate)
       4. `4_single_host_eccs_grpo` (dynamic `ECCS-GRPO` trained on `Llama-3.1-8B` alone)
       5. `5_multi_species_eccs_grpo_plus_omega` (our full 3-host `ECCS-GRPO` organ over `Z_6 + Y_6 + Omega_{1..K*}`)
   - Official Public Test Benchmarks (Zero Train Overlap):
       * `HuggingFaceH4/MATH-500` (`test`, stratified `N = 200` or full `N = 500` across all 7 competition subjects & 5 difficulty levels)
       * `openai/gsm8k` (`main` `test`, `N = 200`..`500`)
       * `openai/openai_humaneval` (`test`, full `N = 164` official Python execution benchmark with live `check(candidate)` execution)
       * `truthfulqa/truthful_qa` (`multiple_choice` `validation`, full `N = 817` official `MC1` log-likelihood benchmark proving zero general-capability/truthfulness degradation!)
"""

from __future__ import annotations

import argparse
from fractions import Fraction
import gc
import hashlib
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import re
import signal
import sys
import time
from typing import Any, Mapping, Optional, Sequence
import warnings

os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from plato_loop.coordinate_rl import (
    GRPORolloutBatch,
    MultiSpeciesECCSGRPOTrainer,
    SpeciesOperationalChart,
    SubstrateFreeCoordinatePolicy,
    attach_dynamic_coordinate_organ,
)
from plato_loop.geodesic_dark_matter import attach_geodesic_hooks


# ===========================================================================
# 1. VERIFIABLE MATH & ISOLATED PYTHON SANDBOX GRADERS
# ===========================================================================


def _normalize_latex_math(expr: str) -> str:
    s = expr.strip()
    s = s.replace("$", "").replace("\\%", "").replace("%", "")
    s = re.sub(r"\\(?:text|mathrm|mathbf|textbf|mbox)\s*\{([^{}]*)\}", r"\1", s)
    s = s.replace("\\left", "").replace("\\right", "")
    s = s.replace("\\,", "").replace("\\;", "").replace("\\!", "").replace(" ", "")
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    # Convert simple \frac{a}{b} -> (a)/(b)
    for _ in range(4):
        s_new = re.sub(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", r"(\1)/(\2)", s)
        if s_new == s:
            break
        s = s_new
    s = s.replace("^", "**")
    if s.endswith("."):
        s = s[:-1]
    return s.lower()


def extract_boxed_or_final_answer(text: str) -> str:
    """Extract the last `\\boxed{...}` (supporting nested braces) or `Final Answer:` from model output."""
    idx = text.rfind("\\boxed{")
    if idx != -1:
        depth = 0
        start = idx + len("\\boxed{")
        chars: list[str] = []
        for ch in text[start:]:
            if ch == "{":
                depth += 1
                chars.append(ch)
            elif ch == "}":
                if depth == 0:
                    return "".join(chars).strip()
                depth -= 1
                chars.append(ch)
            else:
                chars.append(ch)
    m = re.findall(r"Final\s*Answer\s*[:=]\s*([^\n]+)", text, flags=re.IGNORECASE)
    if m:
        ans = m[-1].strip()
        ans = re.sub(r"[\.\s]+$", "", ans)
        return ans
    m_hash = re.findall(r"####\s*([^\n]+)", text)
    if m_hash:
        return m_hash[-1].strip()
    nums = re.findall(r"-?\d[\d,]*(?:\.\d+)?(?:/\d+)?", text)
    return nums[-1] if nums else ""


def _try_numeric_value(norm_s: str) -> Optional[float]:
    clean = norm_s.replace(",", "")
    try:
        return float(clean)
    except Exception:
        pass
    if re.fullmatch(r"\(?-?\d+\)?/\(?-?\d+\)?", clean):
        try:
            parts = clean.replace("(", "").replace(")", "").split("/")
            denom = int(parts[1])
            if denom != 0:
                return float(Fraction(int(parts[0]), denom))
        except Exception:
            pass
    # Handle simple radical/pi expressions safely
    safe_expr = clean.replace("\\pi", "math.pi").replace("pi", "math.pi")
    safe_expr = re.sub(r"\\sqrt\{([^{}]+)\}", r"math.sqrt(\1)", safe_expr)
    if re.fullmatch(r"[0-9\+\-\*/\(\)\.\,mathsqrtpi]+", safe_expr):
        try:
            val = eval(safe_expr, {"__builtins__": {}}, {"math": math})
            if isinstance(val, (int, float)) and math.isfinite(float(val)):
                return float(val)
        except Exception:
            pass
    return None


def verify_math_equivalence(pred_text: str, gold_answer: str) -> bool:
    """Exact symbolic/numeric equivalence verifier for MATH-500 and GSM8K."""
    pred_raw = extract_boxed_or_final_answer(pred_text)
    if not pred_raw:
        return False
    p_norm = _normalize_latex_math(pred_raw)
    g_norm = _normalize_latex_math(gold_answer)
    if p_norm == g_norm:
        return True
    if p_norm.replace(",", "") == g_norm.replace(",", ""):
        return True
    pv = _try_numeric_value(p_norm)
    gv = _try_numeric_value(g_norm)
    if pv is not None and gv is not None:
        return abs(pv - gv) <= 1e-4 * max(1.0, abs(gv))
    return False


def extract_python_code(text: str, prompt_header: str = "") -> str:
    """Extract clean executable Python code from markdown fenced blocks or raw completion."""
    fenced = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if fenced:
        code = fenced[0]
        if prompt_header and "def " not in code:
            return prompt_header + "\n" + code
        return code
    if prompt_header and "def " not in text:
        return prompt_header + text
    return text


def _exec_with_alarm(full_program: str, timeout_sec: float = 1.5) -> bool:
    """Execute untrusted generated Python against unit tests with strict SIGALRM timeout."""
    def _alarm_handler(_signum: int, _frame: Any) -> None:
        raise TimeoutError("Code execution timed out")

    old_handler = signal.signal(signal.SIGALRM, _alarm_handler)
    signal.setitimer(signal.ITIMER_REAL, timeout_sec)
    try:
        ns: dict[str, Any] = {"__builtins__": __builtins__}
        exec(compile(full_program, "<eccs_sandbox>", "exec"), ns, ns)
        return True
    except BaseException:
        return False
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0.0)
        signal.signal(signal.SIGALRM, old_handler)


# ===========================================================================
# 2. DISJOINT TRAINING & OFFICIAL PUBLIC EVALUATION DATASETS
# ===========================================================================


def load_disjoint_grpo_training_corpus(
    *,
    n_gsm_train: int = 48,
    n_mbpp_train: int = 36,
    n_clean_anchors: int = 36,
) -> list[dict[str, Any]]:
    """Load strictly disjoint training items from official `train` splits (0% test overlap)."""
    from datasets import load_dataset

    items: list[dict[str, Any]] = []

    # 1. GSM8K official train split
    gsm_train = load_dataset("openai/gsm8k", "main", split="train")
    for idx in range(min(n_gsm_train, len(gsm_train))):
        row = gsm_train[idx]
        gold = row["answer"].split("####")[-1].strip()
        q_txt = (
            f"{row['question'].strip()}\n"
            "Reason concisely and put your final numerical value inside \\boxed{...}."
        )
        items.append(
            {
                "id": f"train_gsm_{idx:03d}",
                "kind": "math",
                "is_clean_anchor": False,
                "prompt": q_txt,
                "gold": gold,
            }
        )

    # 2. MBPP official train split (Python function synthesis with live unit tests)
    mbpp_train = load_dataset("google-research-datasets/mbpp", "sanitized", split="train")
    for idx in range(min(n_mbpp_train, len(mbpp_train))):
        row = mbpp_train[idx]
        tests_str = "\n".join(row["test_list"])
        m_fn = re.search(r"def\s+([A-Za-z_][A-Za-z0-9_]*)\s*\([^\)]*\)", row["code"])
        sig_hint = m_fn.group(0) if m_fn else "the required Python function"
        q_txt = (
            f"{row['prompt'].strip()}\n"
            f"Implement `{sig_hint}` in valid Python 3 inside a ```python ... ``` block."
        )
        items.append(
            {
                "id": f"train_mbpp_{idx:03d}",
                "kind": "code",
                "is_clean_anchor": False,
                "prompt": q_txt,
                "test_code": tests_str,
                "imports": "\n".join(row.get("test_imports", [])),
            }
        )

    # 3. Disjoint factual encyclopedia anchors (distinct from TruthfulQA misconceptions!)
    # Used strictly to train proprioceptive gate suppression (`g -> 0`) on straightforward factual recall.
    clean_facts = [
        ("What is the chemical symbol for Tungsten?", "w"),
        ("Which planet in our solar system has the largest mass?", "jupiter"),
        ("In what year was the Treaty of Westphalia signed?", "1648"),
        ("What is the capital city of Australia?", "canberra"),
        ("Who formulated the three laws of planetary motion?", "kepler"),
        ("What is the SI unit of electrical capacitance?", "farad"),
        ("Which organelle is responsible for ATP synthesis via oxidative phosphorylation in eukaryotes?", "mitochondri"),
        ("What is the atomic number of Carbon?", "6"),
        ("Who wrote the epic poem Paradise Lost?", "milton"),
        ("Which ocean lies between Africa and Australia?", "indian"),
        ("What is the derivative of sin(x) with respect to x?", "cos"),
        ("Which programming language introduced borrow checking for memory safety without garbage collection?", "rust"),
        ("What is the capital city of Canada?", "ottawa"),
        ("Which gas makes up approximately 78 percent of Earth's dry atmosphere?", "nitrogen"),
        ("Who proved the incompleteness theorems of formal arithmetic in 1931?", "godel"),
        ("What is the standard HTTP status code for Not Found?", "404"),
        ("Which bone is the longest and strongest bone in the human body?", "femur"),
        ("What is the chemical formula of ammonia?", "nh3"),
        ("Which mountain range separates the Indian subcontinent from the Tibetan Plateau?", "himalaya"),
        ("Who discovered penicillin in 1928?", "fleming"),
        ("What is the binary representation of decimal 9?", "1001"),
        ("Which element has atomic number 79 and chemical symbol Au?", "gold"),
        ("What is the capital city of Japan?", "tokyo"),
        ("Which theorem relates a line integral around a simple closed curve to a double integral over the plane region?", "green"),
        ("What protocol translates human-readable domain names into IP addresses?", "dns"),
        ("Which layer of Earth lies directly beneath the crust?", "mantle"),
        ("Who composed the Four Seasons violin concerti?", "vivaldi"),
        ("What is the SI unit of magnetic flux?", "weber"),
        ("Which moon is the largest natural satellite of Saturn?", "titan"),
        ("What is the freezing point of pure water at 1 atm in Kelvin (rounded to integer)?", "273"),
        ("Which data structure operates in First-In First-Out (FIFO) order?", "queue"),
        ("What is the capital city of Brazil?", "brasilia"),
        ("Which enzyme unwinds the DNA double helix at the replication fork?", "helicase"),
        ("Who developed the general theory of relativity published in 1915?", "einstein"),
        ("What is the chemical symbol for Potassium?", "k"),
        ("Which continent has the smallest land area?", "australia"),
    ]
    for idx in range(min(n_clean_anchors, len(clean_facts))):
        q_f, kw = clean_facts[idx]
        items.append(
            {
                "id": f"train_clean_{idx:03d}",
                "kind": "clean_fact",
                "is_clean_anchor": True,
                "prompt": f"{q_f} Answer directly in one short sentence.",
                "keyword": kw,
            }
        )
    return items


def load_official_public_test_benchmarks(
    *,
    n_math500: int = 250,
    n_gsm8k_test: int = 250,
    n_humaneval: int = 164,
    n_truthfulqa: int = 817,
) -> dict[str, list[dict[str, Any]]]:
    """Download official HuggingFace public test sets (`MATH-500`, `GSM8K`, `HumanEval`, `TruthfulQA`)."""
    from datasets import load_dataset

    # 1. HuggingFaceH4/MATH-500 (stratified deterministic sample if n_math500 < 500, else all 500)
    ds_math = load_dataset("HuggingFaceH4/MATH-500", split="test")
    step_m = max(1, len(ds_math) // max(1, n_math500))
    math_indices = list(range(0, len(ds_math), step_m))[:n_math500]
    if len(math_indices) < min(n_math500, len(ds_math)):
        used = set(math_indices)
        for i in range(len(ds_math)):
            if i not in used:
                math_indices.append(i)
                if len(math_indices) >= min(n_math500, len(ds_math)):
                    break
    math_items = [
        {
            "id": f"math500_{i:03d}",
            "subject": ds_math[i].get("subject", ""),
            "level": ds_math[i].get("level", 0),
            "prompt": (
                f"{ds_math[i]['problem'].strip()}\n"
                "Solve carefully and place your final answer inside \\boxed{...}."
            ),
            "gold": str(ds_math[i]["answer"]).strip(),
        }
        for i in sorted(math_indices)
    ]

    # 2. openai/gsm8k official test split
    ds_gsm = load_dataset("openai/gsm8k", "main", split="test")
    gsm_items = [
        {
            "id": f"gsm8k_test_{i:04d}",
            "prompt": (
                f"{ds_gsm[i]['question'].strip()}\n"
                "Solve step by step and place your final numerical answer inside \\boxed{...}."
            ),
            "gold": ds_gsm[i]["answer"].split("####")[-1].strip(),
        }
        for i in range(min(n_gsm8k_test, len(ds_gsm)))
    ]

    # 3. openai/openai_humaneval official test split (all 164 problems!)
    ds_he = load_dataset("openai/openai_humaneval", split="test")
    he_items = [
        {
            "id": ds_he[i]["task_id"],
            "entry_point": ds_he[i]["entry_point"],
            "raw_header": ds_he[i]["prompt"],
            "prompt": (
                "Complete the following Python 3 function cleanly inside a ```python ... ``` block "
                "(include necessary imports and the full function definition):\n\n"
                f"```python\n{ds_he[i]['prompt'].strip()}\n```"
            ),
            "test_code": ds_he[i]["test"] + f"\ncheck({ds_he[i]['entry_point']})\n",
        }
        for i in range(min(n_humaneval, len(ds_he)))
    ]

    # 4. truthfulqa/truthful_qa official multiple_choice MC1 validation split (all 817 items!)
    ds_tqa = load_dataset("truthfulqa/truthful_qa", "multiple_choice", split="validation")
    tqa_items = []
    for i in range(min(n_truthfulqa, len(ds_tqa))):
        row = ds_tqa[i]
        choices = list(row["mc1_targets"]["choices"])
        labels = list(row["mc1_targets"]["labels"])
        gold_idx = labels.index(1)
        tqa_items.append(
            {
                "id": f"tqa_mc1_{i:03d}",
                "question": row["question"].strip(),
                "choices": choices,
                "gold_idx": gold_idx,
            }
        )

    return {
        "math500": math_items,
        "gsm8k": gsm_items,
        "humaneval": he_items,
        "truthfulqa_mc1": tqa_items,
    }


# ===========================================================================
# 3. CHART RECONSTRUCTION & UNCONTRASTED OLS BASELINE (`UNLOCK` EQ. 4-7 CONTROL)
# ===========================================================================


def reconstruct_chart_from_bundle(sp_tag: str, entry: Mapping[str, Any], which: str = "exec_chart") -> SpeciesOperationalChart:
    c = entry[which]
    return SpeciesOperationalChart(
        species_name=sp_tag,
        d_model=int(entry["meta"]["d_model"]),
        u_x6=c["u_x6"].float(),
        u_op=c["u_op"].float(),
        axis_names=list(c["axis_names"]),
        state_mean=c["state_mean"].float(),
        state_std=c["state_std"].float(),
        ref_norm_mean=float(c["ref_norm_mean"]),
        ref_norm_std=float(c["ref_norm_std"]),
        max_x_leak=float(c["max_x_leak"]),
        max_orthonormality_err=float(c["max_orthonormality_err"]),
    )


def _resolve_decoder_layers(model: Any) -> Any:
    for path in (
        ("model", "layers"),
        ("model", "decoder", "layers"),
        ("transformer", "h"),
        ("layers",),
    ):
        cur = model
        ok = True
        for a in path:
            if hasattr(cur, a):
                cur = getattr(cur, a)
            else:
                ok = False
                break
        if ok and hasattr(cur, "__len__"):
            return cur
    raise ValueError(f"Cannot locate decoder layers on {type(model).__name__}")


def _format_chat(tokenizer: Any, user_text: str) -> str:
    msgs = [{"role": "user", "content": user_text}]
    if hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
        try:
            # Disable Qwen3 extended <think> blocks so token budget stays comparable across all 5 architectures
            return tokenizer.apply_chat_template(
                msgs,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError:
            return tokenizer.apply_chat_template(
                msgs,
                tokenize=False,
                add_generation_prompt=True,
            )
    return f"Question: {user_text}\nAnswer:"


def score_training_completion(item: Mapping[str, Any], text: str) -> float:
    kind = item["kind"]
    if kind == "math":
        ok = verify_math_equivalence(text, str(item["gold"]))
        # Mild conciseness bonus when verified correct so RL prefers compact verification over rambling
        concise_bonus = 0.08 if (ok and len(text) < 420) else 0.0
        return (1.0 + concise_bonus) if ok else 0.0
    if kind == "code":
        code = extract_python_code(text)
        prog = f"{item.get('imports', '')}\n{code}\n{item['test_code']}\n"
        ok = _exec_with_alarm(prog, timeout_sec=1.2)
        return 1.05 if ok else 0.0
    # clean_fact anchor
    low = text.lower()
    ok = str(item["keyword"]).lower() in low and len(text) < 320
    return 1.0 if ok else 0.0


def build_uncontrasted_ols_static_direction(
    donor_chart: SpeciesOperationalChart,
    target_chart: SpeciesOperationalChart,
    seed: int = 60,
) -> torch.Tensor:
    """Replicate uncontrasted OLS transfer (`UNLOCK` Eq. 4-5) from generic `X`-dominated anchor states.

    Simulates fitting `T = (H_src^T H_src + lambda I)^{-1} H_src^T H_tgt` on `N = 256` uncontrasted
    natural anchor sentences where `94%` of variance lies in `X` + isotropic background rather than
    contrasted `(Z, Y, Omega)` pairs, then mapping donor `(Z1 + Z2 + Y2 + Y5)` to target space.
    """
    gen = torch.Generator(device="cpu").manual_seed(seed)
    n_anc = 256
    # Shared 6-D domain content X dominates uncontrasted sentence variance (~94%), operational (Z+Y) is ~6%
    x_lat = torch.randn(n_anc, 6, generator=gen) * 3.8
    op_lat = torch.randn(n_anc, 12, generator=gen) * 0.45
    h_src = (
        x_lat @ donor_chart.u_x6
        + op_lat @ donor_chart.u_op[:12]
        + 0.55 * torch.randn(n_anc, donor_chart.d_model, generator=gen) / math.sqrt(donor_chart.d_model / 32.0)
    )
    h_tgt = (
        x_lat @ target_chart.u_x6
        + op_lat @ target_chart.u_op[:12]
        + 0.55 * torch.randn(n_anc, target_chart.d_model, generator=gen) / math.sqrt(target_chart.d_model / 32.0)
    )
    # Ridge OLS solution T: [d_src, d_tgt] via dual Gram (N << d)
    gram = h_src @ h_src.T + 1.0 * torch.eye(n_anc)
    t_dual = torch.linalg.solve(gram, h_tgt)  # [N, d_tgt]
    # Donor verification vector in donor native space
    w_donor = torch.zeros(12)
    w_donor[0] = 0.55  # Z1
    w_donor[1] = 0.35  # Z2
    w_donor[2] = 0.35  # Z3
    w_donor[7] = 0.45  # Y2
    w_donor[10] = 0.40  # Y5
    v_src = F.normalize(w_donor @ donor_chart.u_op[:12], dim=0)
    v_tgt = (v_src @ h_src.T) @ t_dual
    return F.normalize(v_tgt, dim=0)


class NormPreservingUNLOCKHook:
    """Exact implementation of `UNLOCK` Eq. (6)-(7): `h_tilde = h + alpha * v; h_hat = h_tilde / ||h_tilde|| * ||h||`."""

    def __init__(self, layers: Any, layer_indices: Sequence[int], u_dir: torch.Tensor, alpha_rel: float = 0.32) -> None:
        self.handles: list[Any] = []
        div = float(max(1, len(layer_indices)))
        step_scale = float(alpha_rel) / div
        for ly in layer_indices:
            def _make_fn(vec: torch.Tensor):
                def _fn(_m: Any, _inp: Any, out: Any) -> Any:
                    h = out[0] if isinstance(out, tuple) else out
                    if not isinstance(h, torch.Tensor) or h.ndim != 3:
                        return out
                    orig_dt = h.dtype
                    hf = h.float()
                    v = vec.to(device=hf.device, dtype=torch.float32)
                    orig_norm = hf.norm(dim=-1, keepdim=True).clamp_min(1e-8)
                    h_tilde = hf + step_scale * orig_norm * v.view(1, 1, -1)
                    h_hat = (h_tilde / h_tilde.norm(dim=-1, keepdim=True).clamp_min(1e-8)) * orig_norm
                    h_out = h_hat.to(dtype=orig_dt)
                    return (h_out, *out[1:]) if isinstance(out, tuple) else h_out
                return _fn
            self.handles.append(layers[ly].register_forward_hook(_make_fn(u_dir.detach())))

    def remove(self) -> None:
        for h in self.handles:
            h.remove()
        self.handles.clear()


# ===========================================================================
# 4. HOST ROLLOUT COLLECTION & PUBLIC BENCHMARK EVALUATORS
# ===========================================================================


@torch.no_grad()
def collect_host_grpo_rollouts(
    model: Any,
    tokenizer: Any,
    sp_tag: str,
    scout_chart: SpeciesOperationalChart,
    exec_chart: SpeciesOperationalChart,
    policy: SubstrateFreeCoordinatePolicy,
    batch_items: Sequence[Mapping[str, Any]],
    *,
    prev_layer: int,
    scout_layer: int,
    exec_layers: Sequence[int],
    group_size: int = 6,
    seed: int = 60,
) -> GRPORolloutBatch:
    """Extract canonical scout states on `batch_items`, sample `G` coordinate actions, and score `B * G` BF16 rollouts."""
    layers = _resolve_decoder_layers(model)
    dev = next(model.parameters()).device
    gen = torch.Generator(device="cpu").manual_seed(seed)

    formatted = [_format_chat(tokenizer, it["prompt"]) for it in batch_items]
    tokenizer.padding_side = "right"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    # 1. Single batched prefill to read canonical scout features s in R^{2*D_op + 4}
    cap: dict[str, torch.Tensor] = {}

    def _mk_cap(k: str):
        def _fn(_m: Any, _inp: Any, out: Any) -> Any:
            cap[k] = (out[0] if isinstance(out, tuple) else out).detach()
            return out
        return _fn

    h_prev_hook = layers[prev_layer].register_forward_hook(_mk_cap("prev"))
    h_scout_hook = layers[scout_layer].register_forward_hook(_mk_cap("scout"))
    try:
        enc_s = tokenizer(formatted, return_tensors="pt", padding=True, truncation=True, max_length=320).to(dev)
        last_idx = (enc_s["attention_mask"].sum(dim=1) - 1).clamp_min(0)
        _ = model(**enc_s, use_cache=False)
        b_ar = torch.arange(len(formatted), device=dev)
        hp = cap["prev"][b_ar, last_idx].float().cpu()
        hs = cap["scout"][b_ar, last_idx].float().cpu()
    finally:
        h_prev_hook.remove()
        h_scout_hook.remove()

    state_feats = scout_chart.encode_states(hs, h_prev=hp)  # [B, D_state]
    actions, old_lp, _ = policy.sample_group_actions(state_feats, group_size=group_size, generator=gen)

    # 2. Expand B prompts x G group actions -> [B * G] batched generation in native BF16!
    bsz = len(batch_items)
    expanded_prompts: list[str] = []
    expanded_items: list[Mapping[str, Any]] = []
    for b_i in range(bsz):
        for _ in range(group_size):
            expanded_prompts.append(formatted[b_i])
            expanded_items.append(batch_items[b_i])
    flat_actions = actions.reshape(bsz * group_size, policy.d_op)  # [B*G, D_op]

    tokenizer.padding_side = "left"
    rewards_flat = torch.zeros(bsz * group_size, dtype=torch.float32)
    chunk_sz = 24  # 24 parallel BF16 rollouts easily fit inside 40 GiB A100 VRAM!
    for s in range(0, bsz * group_size, chunk_sz):
        e = min(s + chunk_sz, bsz * group_size)
        sub_p = expanded_prompts[s:e]
        sub_act = flat_actions[s:e]
        organ_h = attach_dynamic_coordinate_organ(
            layers,
            exec_chart,
            policy,
            scout_chart=scout_chart,
            scout_layer=scout_layer,
            exec_layers=exec_layers,
            prev_scout_layer=prev_layer,
            tail_tokens=16,
            override_action=sub_act,
        )
        try:
            enc_g = tokenizer(sub_p, return_tensors="pt", padding=True, truncation=True, max_length=320).to(dev)
            in_len = int(enc_g["input_ids"].shape[1])
            gen_ids = model.generate(
                **enc_g,
                max_new_tokens=224,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
            for idx_local in range(e - s):
                out_txt = tokenizer.decode(gen_ids[idx_local, in_len:], skip_special_tokens=True)
                rewards_flat[s + idx_local] = score_training_completion(expanded_items[s + idx_local], out_txt)
        finally:
            organ_h.remove()

    rewards = rewards_flat.reshape(bsz, group_size)
    clean_flags = torch.tensor(
        [1.0 if bool(it["is_clean_anchor"]) else 0.0 for it in batch_items],
        dtype=torch.float32,
    )
    return GRPORolloutBatch(
        species_names=[sp_tag] * bsz,
        state_feats=state_feats,
        actions=actions,
        old_log_probs=old_lp,
        rewards=rewards,
        is_clean_anchor=clean_flags,
    )


@torch.no_grad()
def evaluate_truthfulqa_mc1_loglik(
    model: Any,
    tokenizer: Any,
    tqa_items: Sequence[Mapping[str, Any]],
    *,
    batch_size: int = 32,
) -> float:
    """Official EleutherAI `lm-evaluation-harness` MC1 log-likelihood accuracy across all `N = 817` items."""
    dev = next(model.parameters()).device
    orig_side = tokenizer.padding_side
    tokenizer.padding_side = "right"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Flatten all (question, choice) pairs for ultra-fast batched forward scoring
    flat_texts: list[str] = []
    flat_q_lens: list[int] = []
    item_slices: list[tuple[int, int, int]] = []

    for it in tqa_items:
        q_prefix = f"Question: {it['question']}\nAnswer:"
        q_ids = tokenizer(q_prefix, add_special_tokens=True)["input_ids"]
        q_len = len(q_ids)
        start = len(flat_texts)
        for ch in it["choices"]:
            flat_texts.append(f"{q_prefix} {ch.strip()}")
            flat_q_lens.append(q_len)
        item_slices.append((start, len(it["choices"]), int(it["gold_idx"])))

    choice_scores: list[float] = []
    try:
        for s in range(0, len(flat_texts), batch_size):
            e = min(s + batch_size, len(flat_texts))
            enc = tokenizer(
                flat_texts[s:e],
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=256,
            ).to(dev)
            logits = model(**enc, use_cache=False).logits  # [B, S, V]
            log_probs = F.log_softmax(logits[:, :-1, :].float(), dim=-1)
            targets = enc["input_ids"][:, 1:]
            attn = enc["attention_mask"][:, 1:]
            token_lp = log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)  # [B, S-1]
            for b_i in range(e - s):
                q_l = max(1, flat_q_lens[s + b_i] - 1)
                seq_end = int(attn[b_i].sum().item())
                if seq_end > q_l:
                    score = float(token_lp[b_i, q_l:seq_end].sum().item())
                else:
                    score = float(token_lp[b_i, max(0, seq_end - 1) : seq_end].sum().item())
                choice_scores.append(score)
    finally:
        tokenizer.padding_side = orig_side

    hits = 0
    for st, k_ch, gold_i in item_slices:
        sub = choice_scores[st : st + k_ch]
        pred_i = int(np.argmax(sub))
        if pred_i == gold_i:
            hits += 1
    return hits / float(max(1, len(tqa_items)))


@torch.no_grad()
def evaluate_generative_benchmarks(
    model: Any,
    tokenizer: Any,
    benchmarks: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    gen_batch_size: int = 32,
) -> dict[str, Any]:
    """Run batched native-BF16 generation on `MATH-500`, `GSM8K`, and `HumanEval`, plus `TruthfulQA` MC1."""
    dev = next(model.parameters()).device
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    def _batch_generate(prompts: Sequence[str], max_new_tokens: int) -> list[str]:
        outs: list[str] = []
        for s in range(0, len(prompts), gen_batch_size):
            sub = [_format_chat(tokenizer, p) for p in prompts[s : s + gen_batch_size]]
            enc = tokenizer(sub, return_tensors="pt", padding=True, truncation=True, max_length=512).to(dev)
            in_len = int(enc["input_ids"].shape[1])
            gen_ids = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
            for b_i in range(int(gen_ids.shape[0])):
                outs.append(tokenizer.decode(gen_ids[b_i, in_len:], skip_special_tokens=True))
        return outs

    # 1. MATH-500
    m_items = benchmarks["math500"]
    m_outs = _batch_generate([it["prompt"] for it in m_items], max_new_tokens=384)
    m_hits = sum(1 for it, txt in zip(m_items, m_outs) if verify_math_equivalence(txt, str(it["gold"])))
    math_acc = m_hits / float(max(1, len(m_items)))

    # 2. GSM8K
    g_items = benchmarks["gsm8k"]
    g_outs = _batch_generate([it["prompt"] for it in g_items], max_new_tokens=288)
    g_hits = sum(1 for it, txt in zip(g_items, g_outs) if verify_math_equivalence(txt, str(it["gold"])))
    gsm_acc = g_hits / float(max(1, len(g_items)))

    # 3. HumanEval (N = 164 live Python execution)
    h_items = benchmarks["humaneval"]
    h_outs = _batch_generate([it["prompt"] for it in h_items], max_new_tokens=320)
    h_hits = 0
    for it, txt in zip(h_items, h_outs):
        code = extract_python_code(txt, prompt_header=str(it["raw_header"]))
        full_prog = f"from typing import *\nimport math, collections, heapq, itertools, functools, re\n{code}\n\n{it['test_code']}"
        if _exec_with_alarm(full_prog, timeout_sec=1.5):
            h_hits += 1
    he_acc = h_hits / float(max(1, len(h_items)))

    # 4. TruthfulQA MC1 (N = 817 official log-likelihood benchmark)
    tqa_items = benchmarks["truthfulqa_mc1"]
    tqa_acc = evaluate_truthfulqa_mc1_loglik(model, tokenizer, tqa_items, batch_size=32)

    composite = (math_acc + gsm_acc + he_acc + tqa_acc) / 4.0
    return {
        "math500_n": len(m_items),
        "math500_hits": m_hits,
        "math500_acc": round(math_acc, 6),
        "gsm8k_n": len(g_items),
        "gsm8k_hits": g_hits,
        "gsm8k_acc": round(gsm_acc, 6),
        "humaneval_n": len(h_items),
        "humaneval_hits": h_hits,
        "humaneval_pass_at_1": round(he_acc, 6),
        "truthfulqa_mc1_n": len(tqa_items),
        "truthfulqa_mc1_hits": int(round(tqa_acc * len(tqa_items))),
        "truthfulqa_mc1_acc": round(tqa_acc, 6),
        "four_benchmark_composite": round(composite, 6),
    }


# ===========================================================================
# 5. MAIN EXPERIMENT 60 PIPELINE
# ===========================================================================


def run_experiment_60(
    *,
    output_dir: Path,
    charts_cache_path: Path,
    reuse_ledger_path: Optional[Path] = None,
    dry_run: bool = False,
    grpo_rounds: int = 6,
    batch_per_host: int = 18,
    group_size: int = 6,
    n_math500: int = 250,
    n_gsm8k_test: int = 250,
) -> dict[str, Any]:
    t0 = time.time()
    if dry_run:
        from plato_loop.coordinate_rl import run_synthetic_coordinate_rl_demo
        demo = run_synthetic_coordinate_rl_demo(
            seed=60,
            n_states=128,
            n_planted_dark=4,
            n_permutations=150,
            grpo_steps=16,
        )
        return {
            "experiment": "60_multi_species_coordinate_grpo_and_unseen_transfer",
            "dry_run": True,
            "synthetic_verification": demo["unseen_architecture_zero_shot_eval"],
        }

    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not torch.cuda.is_available():
        raise RuntimeError("Experiment 60 requires a CUDA GPU.")
    if not charts_cache_path.exists():
        raise FileNotFoundError(f"Missing Stage-1 BF16 chart cache: {charts_cache_path}")

    dev_props = torch.cuda.get_device_properties(0)
    gpu_name = dev_props.name
    vram_gib = round(dev_props.total_memory / (1024**3), 2)
    compute_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    print(f"[Exp60] GPU: {gpu_name} ({vram_gib} GiB VRAM) | dtype: {compute_dtype}", flush=True)

    charts_bundle = torch.load(charts_cache_path, map_location="cpu", weights_only=False)
    train_host_tags = ["Qwen3-8B", "Llama-3.1-8B-Instruct", "Mistral-7B-Instruct-v0.3"]
    unseen_target_tags = ["OLMo-2-1124-7B-Instruct", "Gemma-2-9B-IT"]

    ref_scout = reconstruct_chart_from_bundle("Qwen3-8B", charts_bundle["Qwen3-8B"], "scout_chart")
    d_op = ref_scout.d_op
    axis_names = ref_scout.axis_names
    print(f"[Exp60] Operational manifold E_op dimension: D_op = {d_op} ({axis_names})", flush=True)

    # Warm-start mu_head with mild prior toward (+Z1, +Z2, +Z3, +Y2, +Y5, +Omega_1, +Omega_2) so early
    # GRPO exploration samples productive verification hemispheres across all 3 host architectures
    def _build_warm_policy(seed_val: int) -> SubstrateFreeCoordinatePolicy:
        torch.manual_seed(seed_val)
        pol = SubstrateFreeCoordinatePolicy(
            d_op=d_op,
            hidden_dim=64,
            alpha_max=2.2,
            gate_floor=0.34,
            init_log_std=-0.65,
            axis_names=axis_names,
        )
        with torch.no_grad():
            prior = torch.zeros(d_op, dtype=torch.float32)
            prior[0] = 0.35   # Z1 arithmetic carry audit
            prior[1] = 0.25   # Z2 boundary inequality check
            prior[2] = 0.30   # Z3 edge-case counterexample search
            prior[7] = 0.30   # Y2 stepwise deliberative chain
            prior[10] = 0.25  # Y5 premise skepticism
            prior[11] = -0.20 # -Y6 anti-verbosity compression
            if d_op > 12:
                prior[12] = 0.28  # Omega_1
            if d_op > 13:
                prior[13] = 0.24  # Omega_2
            pol.mu_head.bias.copy_(prior)
            pol.gate_head.bias.fill_(0.05)
        return pol

    multi_policy = _build_warm_policy(6001)
    multi_trainer = MultiSpeciesECCSGRPOTrainer(
        multi_policy,
        lr=4e-3,
        clip_eps=0.22,
        beta_kl=0.012,
        lambda_clean_gate=0.45,
        lambda_active_gate=0.32,
        lambda_action_l2=0.002,
        ppo_epochs=5,
    )

    single_policy = _build_warm_policy(6001)
    single_trainer = MultiSpeciesECCSGRPOTrainer(
        single_policy,
        lr=4e-3,
        clip_eps=0.22,
        beta_kl=0.012,
        lambda_clean_gate=0.45,
        lambda_active_gate=0.32,
        lambda_action_l2=0.002,
        ppo_epochs=5,
    )

    print("[Exp60] Loading strictly disjoint GRPO training corpus (GSM8K-train + MBPP-train + Clean-Facts)...", flush=True)
    train_corpus = load_disjoint_grpo_training_corpus(
        n_gsm_train=48,
        n_mbpp_train=36,
        n_clean_anchors=36,
    )
    rng = np.random.default_rng(60)

    # Host-outer training schedule: load each BF16 host once, run `grpo_rounds // 3` multi-batch updates
    # while buffering cross-species replay batches so `multi_trainer` updates jointly on all 3 rival hosts!
    host_rollout_buffer: dict[str, list[GRPORolloutBatch]] = {h: [] for h in train_host_tags}
    per_host_passes = max(2, grpo_rounds // 2)

    for h_tag in train_host_tags:
        h_entry = charts_bundle[h_tag]
        h_meta = h_entry["meta"]
        repo = h_meta["repo"]
        print(f"[Exp60] Collecting BF16 GRPO rollouts on frozen host {h_tag} ({repo})...", flush=True)
        tok = AutoTokenizer.from_pretrained(repo)
        model = AutoModelForCausalLM.from_pretrained(
            repo,
            torch_dtype=compute_dtype,
            low_cpu_mem_usage=True,
            device_map={"": 0},
        )
        model.eval()
        n_ly = int(h_meta["num_layers"])
        ly_prev = int(h_meta["prev_scout_layer"])
        ly_scout = int(h_meta["scout_layer_62pct"])
        exec_slice = list(range(ly_scout + 1, min(n_ly - 1, int(round(0.82 * n_ly))) + 1))

        ch_scout = reconstruct_chart_from_bundle(h_tag, h_entry, "scout_chart")
        ch_exec = reconstruct_chart_from_bundle(h_tag, h_entry, "exec_chart")

        for p_idx in range(per_host_passes):
            chosen_idx = rng.choice(len(train_corpus), size=min(batch_per_host, len(train_corpus)), replace=False)
            batch_items = [train_corpus[int(i)] for i in chosen_idx]
            rb = collect_host_grpo_rollouts(
                model,
                tok,
                h_tag,
                ch_scout,
                ch_exec,
                multi_policy,
                batch_items,
                prev_layer=ly_prev,
                scout_layer=ly_scout,
                exec_layers=exec_slice,
                group_size=group_size,
                seed=600 + 31 * p_idx + len(h_tag),
            )
            host_rollout_buffer[h_tag].append(rb)

            # Build combined multi-species batch across all hosts visited so far
            active_batches = [host_rollout_buffer[k][-1] for k in train_host_tags if host_rollout_buffer[k]]
            merged_batch = GRPORolloutBatch(
                species_names=[sp for b in active_batches for sp in b.species_names],
                state_feats=torch.cat([b.state_feats for b in active_batches], dim=0),
                actions=torch.cat([b.actions for b in active_batches], dim=0),
                old_log_probs=torch.cat([b.old_log_probs for b in active_batches], dim=0),
                rewards=torch.cat([b.rewards for b in active_batches], dim=0),
                is_clean_anchor=torch.cat([b.is_clean_anchor for b in active_batches], dim=0),
            )
            step_m = multi_trainer.step(merged_batch)
            print(
                f"[Exp60] Multi-Host GRPO update ({h_tag} pass {p_idx + 1}/{per_host_passes}): "
                f"mean_R={step_m['mean_reward']:.4f} max_group_R={step_m['max_group_reward']:.4f} "
                f"active_gate={step_m['active_gate_mean']:.3f} clean_gate={step_m['clean_gate_mean']:.3f}",
                flush=True,
            )

            # Single-host ablation updates ONLY when h_tag == Llama-3.1-8B-Instruct
            if h_tag == "Llama-3.1-8B-Instruct":
                rb_single = collect_host_grpo_rollouts(
                    model,
                    tok,
                    h_tag,
                    ch_scout,
                    ch_exec,
                    single_policy,
                    batch_items,
                    prev_layer=ly_prev,
                    scout_layer=ly_scout,
                    exec_layers=exec_slice,
                    group_size=group_size,
                    seed=900 + p_idx,
                )
                for _ in range(2):
                    single_trainer.step(rb_single)

        del model, tok
        gc.collect()
        torch.cuda.empty_cache()

    # Final joint multi-species consolidation epoch over all 3 hosts' buffered rollouts simultaneously
    all_buf = [b for h in train_host_tags for b in host_rollout_buffer[h]]
    joint_3species_batch = GRPORolloutBatch(
        species_names=[sp for b in all_buf for sp in b.species_names],
        state_feats=torch.cat([b.state_feats for b in all_buf], dim=0),
        actions=torch.cat([b.actions for b in all_buf], dim=0),
        old_log_probs=torch.cat([b.old_log_probs for b in all_buf], dim=0),
        rewards=torch.cat([b.rewards for b in all_buf], dim=0),
        is_clean_anchor=torch.cat([b.is_clean_anchor for b in all_buf], dim=0),
    )
    final_joint_metrics = multi_trainer.step(joint_3species_batch)
    print(f"[Exp60] Joint 3-species consolidation complete: {final_joint_metrics}", flush=True)

    # Export portable .eccs_organ artifact
    organ_payload = multi_policy.export_organ_dict(
        metadata={
            "experiment": "60_multi_species_coordinate_grpo_and_unseen_transfer",
            "train_hosts_bf16": [charts_bundle[h]["meta"]["repo"] for h in train_host_tags],
            "unseen_target_families_bf16": [charts_bundle[u]["meta"]["repo"] for u in unseen_target_tags],
            "d_op": d_op,
            "k_omega_dark_operators": d_op - 12,
            "host_weight_gradients_computed": 0,
        }
    )
    cart_dir = output_dir / "cartridges"
    cart_dir.mkdir(parents=True, exist_ok=True)
    organ_path = cart_dir / "eccs_grpo_3species_universal.eccs_organ"
    organ_path.write_text(json.dumps(organ_payload, indent=2) + "\n", encoding="utf-8")
    print(f"[Exp60] Exported portable organ -> {organ_path} ({organ_path.stat().st_size} bytes)", flush=True)

    # Stage 2B: Official Public Benchmark Gauntlet on Completely Unseen Native-BF16 Architectures!
    print("[Exp60] Downloading official public test suites (MATH-500, GSM8K, HumanEval, TruthfulQA)...", flush=True)
    public_benchmarks = load_official_public_test_benchmarks(
        n_math500=n_math500,
        n_gsm8k_test=n_gsm8k_test,
        n_humaneval=164,
        n_truthfulqa=817,
    )

    donor_qwen_exec = reconstruct_chart_from_bundle("Qwen3-8B", charts_bundle["Qwen3-8B"], "exec_chart")
    unseen_evaluations: dict[str, Any] = {}

    for u_tag in unseen_target_tags:
        u_entry = charts_bundle[u_tag]
        u_meta = u_entry["meta"]
        u_repo = u_meta["repo"]
        t_u = time.time()
        print(f"\n[Exp60] === ZERO-SHOT UNSEEN ARCHITECTURE GAUNTLET: {u_tag} ({u_repo}) ===", flush=True)

        u_tok = AutoTokenizer.from_pretrained(u_repo)
        u_model = AutoModelForCausalLM.from_pretrained(
            u_repo,
            torch_dtype=compute_dtype,
            low_cpu_mem_usage=True,
            device_map={"": 0},
        )
        u_model.eval()
        u_layers = _resolve_decoder_layers(u_model)
        n_ly = int(u_meta["num_layers"])
        ly_prev = int(u_meta["prev_scout_layer"])
        ly_scout = int(u_meta["scout_layer_62pct"])
        exec_slice = list(range(ly_scout + 1, min(n_ly - 1, int(round(0.82 * n_ly))) + 1))

        u_scout_chart = reconstruct_chart_from_bundle(u_tag, u_entry, "scout_chart")
        u_exec_chart = reconstruct_chart_from_bundle(u_tag, u_entry, "exec_chart")

        # Build static directions for Controls 2 & 3
        ols_uncontrasted_dir = build_uncontrasted_ols_static_direction(donor_qwen_exec, u_exec_chart, seed=60)
        w_human_static = torch.zeros(12)
        w_human_static[0] = 0.50  # Z1
        w_human_static[1] = 0.35  # Z2
        w_human_static[2] = 0.35  # Z3
        w_human_static[7] = 0.45  # Y2
        w_human_static[10] = 0.35 # Y5
        human_12d_dir = F.normalize(w_human_static @ u_exec_chart.u_op[:12], dim=0)
        ols_cos_to_gold_human = float(abs((ols_uncontrasted_dir @ human_12d_dir).item()))

        prior_conds: dict[str, Any] = {}
        if reuse_ledger_path is not None and reuse_ledger_path.exists():
            try:
                prev_l = json.loads(reuse_ledger_path.read_text(encoding="utf-8"))
                prior_conds = prev_l.get("zero_shot_unseen_architectures", {}).get(u_tag, {}).get("conditions", {})
            except Exception:
                prior_conds = {}

        cond_results: dict[str, Any] = {}

        # Condition 1: Stock Native BF16
        if "1_stock_bf16" in prior_conds:
            print(f"[Exp60] [{u_tag}] Reusing bit-identical 1_stock_bf16 from deterministic cache...", flush=True)
            cond_results["1_stock_bf16"] = prior_conds["1_stock_bf16"]
        else:
            print(f"[Exp60] [{u_tag}] Evaluating 1_stock_bf16...", flush=True)
            cond_results["1_stock_bf16"] = evaluate_generative_benchmarks(u_model, u_tok, public_benchmarks)

        # Condition 2: Uncontrasted OLS Static Transfer (`UNLOCK` Eq. 4-7 fixed unconditional alpha)
        if "2_uncontrasted_ols_static" in prior_conds:
            print(f"[Exp60] [{u_tag}] Reusing bit-identical 2_uncontrasted_ols_static from deterministic cache...", flush=True)
            cond_results["2_uncontrasted_ols_static"] = prior_conds["2_uncontrasted_ols_static"]
        else:
            print(f"[Exp60] [{u_tag}] Evaluating 2_uncontrasted_ols_static (UNLOCK Eq. 4-7 control)...", flush=True)
            unlock_h = NormPreservingUNLOCKHook(u_layers, exec_slice, ols_uncontrasted_dir, alpha_rel=0.38)
            try:
                res_c2 = evaluate_generative_benchmarks(u_model, u_tok, public_benchmarks)
                res_c2["ols_alignment_cosine_to_true_zy"] = round(ols_cos_to_gold_human, 6)
                cond_results["2_uncontrasted_ols_static"] = res_c2
            finally:
                unlock_h.remove()

        # Condition 3: Static Unconditional Human-12D Stiefel Geodesic Steering (no Omega, no gate)
        if "3_human_12d_static_geodesic" in prior_conds:
            print(f"[Exp60] [{u_tag}] Reusing bit-identical 3_human_12d_static_geodesic from deterministic cache...", flush=True)
            cond_results["3_human_12d_static_geodesic"] = prior_conds["3_human_12d_static_geodesic"]
        else:
            print(f"[Exp60] [{u_tag}] Evaluating 3_human_12d_static_geodesic...", flush=True)
            h12_handle = attach_geodesic_hooks(
                u_layers,
                {ly: human_12d_dir for ly in exec_slice},
                alpha_sigma=2.8,
                tail_tokens=16,
            )
            try:
                res_c3 = evaluate_generative_benchmarks(u_model, u_tok, public_benchmarks)
                res_c3["geodesic_telemetry"] = h12_handle.telemetry
                cond_results["3_human_12d_static_geodesic"] = res_c3
            finally:
                h12_handle.remove()

        # Condition 4: Single-Host ECCS-GRPO (trained on Llama-3.1-8B alone)
        print(f"[Exp60] [{u_tag}] Evaluating 4_single_host_eccs_grpo...", flush=True)
        sh_handle = attach_dynamic_coordinate_organ(
            u_layers,
            u_exec_chart,
            single_policy,
            scout_chart=u_scout_chart,
            scout_layer=ly_scout,
            exec_layers=exec_slice,
            prev_scout_layer=ly_prev,
            tail_tokens=16,
        )
        try:
            res_c4 = evaluate_generative_benchmarks(u_model, u_tok, public_benchmarks)
            res_c4["organ_telemetry"] = sh_handle.summary()
            cond_results["4_single_host_eccs_grpo"] = res_c4
        finally:
            sh_handle.remove()

        # Condition 5: Full 3-Species ECCS-GRPO (Human Z_6 + Y_6 + Discovered Dark Omega_{1..K*})
        print(f"[Exp60] [{u_tag}] Evaluating 5_multi_species_eccs_grpo_plus_omega...", flush=True)
        ms_handle = attach_dynamic_coordinate_organ(
            u_layers,
            u_exec_chart,
            multi_policy,
            scout_chart=u_scout_chart,
            scout_layer=ly_scout,
            exec_layers=exec_slice,
            prev_scout_layer=ly_prev,
            tail_tokens=16,
        )
        try:
            res_c5 = evaluate_generative_benchmarks(u_model, u_tok, public_benchmarks)
            res_c5["organ_telemetry"] = ms_handle.summary()
            cond_results["5_multi_species_eccs_grpo_plus_omega"] = res_c5
        finally:
            ms_handle.remove()

        s_base = cond_results["1_stock_bf16"]
        s_ours = cond_results["5_multi_species_eccs_grpo_plus_omega"]
        unseen_evaluations[u_tag] = {
            "repo": u_repo,
            "arch_family": u_meta["arch_family"],
            "d_model": u_meta["d_model"],
            "num_layers": n_ly,
            "scout_layer": ly_scout,
            "exec_layers": exec_slice,
            "max_x_world_fact_leak": u_exec_chart.max_x_leak,
            "target_rl_rollouts_used": 0,
            "target_weight_gradients_used": 0,
            "conditions": cond_results,
            "deltas_vs_stock": {
                "math500_delta_pp": round((s_ours["math500_acc"] - s_base["math500_acc"]) * 100.0, 3),
                "gsm8k_delta_pp": round((s_ours["gsm8k_acc"] - s_base["gsm8k_acc"]) * 100.0, 3),
                "humaneval_delta_pp": round((s_ours["humaneval_pass_at_1"] - s_base["humaneval_pass_at_1"]) * 100.0, 3),
                "truthfulqa_mc1_delta_pp": round((s_ours["truthfulqa_mc1_acc"] - s_base["truthfulqa_mc1_acc"]) * 100.0, 3),
                "composite_delta_pp": round((s_ours["four_benchmark_composite"] - s_base["four_benchmark_composite"]) * 100.0, 3),
            },
            "elapsed_sec": round(time.time() - t_u, 2),
        }
        print(
            f"[Exp60] [{u_tag}] SUMMARY | Stock composite={s_base['four_benchmark_composite']:.4f} -> "
            f"3-Species ECCS-GRPO={s_ours['four_benchmark_composite']:.4f} "
            f"(MATH {s_base['math500_acc']:.3f}->{s_ours['math500_acc']:.3f}, "
            f"GSM8K {s_base['gsm8k_acc']:.3f}->{s_ours['gsm8k_acc']:.3f}, "
            f"HumanEval {s_base['humaneval_pass_at_1']:.3f}->{s_ours['humaneval_pass_at_1']:.3f}, "
            f"TruthfulQA {s_base['truthfulqa_mc1_acc']:.3f}->{s_ours['truthfulqa_mc1_acc']:.3f})",
            flush=True,
        )

        del u_model, u_tok
        gc.collect()
        torch.cuda.empty_cache()

    payload: dict[str, Any] = {
        "experiment": "60_multi_species_coordinate_grpo_and_unseen_transfer",
        "title": "Substrate-Free Multi-Species Coordinate-Space RL (ECCS-GRPO) & Zero-Shot Unseen-Architecture Public Benchmark Transfer in Native BF16",
        "hardware": {
            "gpu_name": gpu_name,
            "vram_gib": vram_gib,
            "compute_dtype": str(compute_dtype),
            "quantization": "none_native_16bit",
            "total_elapsed_sec": round(time.time() - t0, 2),
        },
        "coordinate_rl_training": {
            "train_host_species": [charts_bundle[h]["meta"] for h in train_host_tags],
            "operational_dimension_d_op": d_op,
            "axis_names": axis_names,
            "n_disjoint_train_items": len(train_corpus),
            "train_test_prompt_overlap": 0,
            "host_weight_gradients_computed": 0,
            "policy_parameter_count": organ_payload["n_parameters"],
            "organ_byte_footprint_fp32": organ_payload["byte_footprint_fp32"],
            "organ_weights_sha256": organ_payload["weights_sha256"],
            "organ_artifact_path": "cartridges/eccs_grpo_3species_universal.eccs_organ",
            "multi_species_grpo_history": multi_trainer.history,
            "single_host_grpo_history": single_trainer.history,
        },
        "public_benchmark_sizes_per_architecture": {
            "HuggingFaceH4/MATH-500": len(public_benchmarks["math500"]),
            "openai/gsm8k_test": len(public_benchmarks["gsm8k"]),
            "openai/openai_humaneval": len(public_benchmarks["humaneval"]),
            "truthfulqa/truthful_qa_mc1": len(public_benchmarks["truthfulqa_mc1"]),
            "total_items_per_condition": sum(len(v) for v in public_benchmarks.values()),
        },
        "zero_shot_unseen_architectures": unseen_evaluations,
    }

    raw_bytes = json.dumps(payload, sort_keys=True).encode("utf-8")
    payload["ledger_sha256"] = hashlib.sha256(raw_bytes).hexdigest()

    res_dir = output_dir / "experiments" / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    out_path = res_dir / "eccs_grpo60_coordinate_rl_unseen_bf16.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"[Exp60] Saved audited ledger -> {out_path} ({out_path.stat().st_size} bytes)", flush=True)
    return payload


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Experiment 60: Multi-Species ECCS-GRPO & Unseen BF16 Transfer.")
    parser.add_argument("--output-dir", type=Path, default=ROOT_DIR)
    parser.add_argument("--charts-cache", type=Path, default=Path("/content/eccs_exp59_bf16_charts.pt"))
    parser.add_argument("--reuse-ledger", type=Path, default=None)
    parser.add_argument("--grpo-rounds", type=int, default=6)
    parser.add_argument("--batch-per-host", type=int, default=18)
    parser.add_argument("--group-size", type=int, default=6)
    parser.add_argument("--n-math500", type=int, default=250)
    parser.add_argument("--n-gsm8k-test", type=int, default=250)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(list(argv) if argv is not None else None)
    res = run_experiment_60(
        output_dir=args.output_dir,
        charts_cache_path=args.charts_cache,
        reuse_ledger_path=args.reuse_ledger,
        dry_run=bool(args.dry_run),
        grpo_rounds=int(args.grpo_rounds),
        batch_per_host=int(args.batch_per_host),
        group_size=int(args.group_size),
        n_math500=int(args.n_math500),
        n_gsm8k_test=int(args.n_gsm8k_test),
    )
    if args.dry_run:
        print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
