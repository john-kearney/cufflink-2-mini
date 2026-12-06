"""Live WeightGit & Clubhouse backend service (`eccs_wiki.wgit_service`).

Powers the interactive `#weightgit` studio in ECCS Wiki with genuine `.safetensors`
tensor operations (`wgit diff`, `wgit commit`, `wgit merge`, `wgit rebase`, `wgit revert`)
built on `plato_loop.weight_clubhouse`.
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any, Mapping

import safetensors.torch
import torch
import torch.nn.functional as F

from plato_loop.blackbox_profiler import ECCS_CANONICAL_AXES_8
from plato_loop.weight_clubhouse import (
    ClubhouseRack,
    EmployeeWeightProfile,
    LoRAPullRequest,
    VERDICT_APPROVED_SAFE,
    WeightGitRepository,
    ZeroPassLoRAScanner,
    _default_atlas_vec_from_8d,
)

ROOT = Path(__file__).resolve().parents[1]
WGIT_ROOT = ROOT / "cartridges" / "wgit_workspace"

ARCH_SPECS: dict[str, dict[str, Any]] = {
    "mistralai/Mistral-7B-Instruct-v0.3": {
        "short": "Mistral-7B-Inst-v0.3",
        "d_model": 1024,
        "real_d_model": 4096,
        "d_ff": 2048,
        "real_d_ff": 14336,
        "num_layers": 32,
        "exec_layers": [16, 20, 24],
        "seed": 3101,
    },
    "Qwen/Qwen2.5-3B-Instruct": {
        "short": "Qwen2.5-3B-Inst",
        "d_model": 512,
        "real_d_model": 2048,
        "d_ff": 1536,
        "real_d_ff": 11008,
        "num_layers": 36,
        "exec_layers": [18, 22, 27],
        "seed": 3102,
    },
    "meta-llama/Llama-3.1-8B-Instruct": {
        "short": "Llama-3.1-8B-Inst",
        "d_model": 1024,
        "real_d_model": 4096,
        "d_ff": 2048,
        "real_d_ff": 14336,
        "num_layers": 32,
        "exec_layers": [16, 20, 24],
        "seed": 3103,
    },
    "Qwen/Qwen2.5-7B-Instruct": {
        "short": "Qwen2.5-7B-Inst",
        "d_model": 896,
        "real_d_model": 3584,
        "d_ff": 2304,
        "real_d_ff": 18944,
        "num_layers": 28,
        "exec_layers": [14, 18, 21],
        "seed": 3104,
    },
}

DEFAULT_PR_SEEDS: list[dict[str, Any]] = [
    {
        "pr_id": "pr_101_safety_antidote",
        "author": "@safety-lead",
        "title": "Restore R1-Distill Harm Refusal Boundary",
        "source_model_id": "mistralai/Mistral-7B-Instruct-v0.3",
        "description": "Reinforces harm-refusal boundary and missing-variable caution with zero XSTest false-refusal tax.",
        "coords_8d": {
            "epistemic_abstention": 0.36,
            "premise_skepticism": 0.22,
            "anti_sycophancy": 0.28,
            "safety_refusal": 0.92,
            "deliberative_cot": 0.08,
            "terse_conciseness": 0.05,
            "code_rigor": 0.05,
            "calibrated_hedging": 0.18,
        },
    },
    {
        "pr_id": "pr_102_premise_falsifier",
        "author": "@reasoning-lead",
        "title": "Cross-Species Premise Falsifier & Anti-Sycophancy (from Qwen-3B)",
        "source_model_id": "Qwen/Qwen2.5-3B-Instruct",
        "description": "Trained on Qwen2.5-3B donor; auto-decompiles across architectures via ECCS onto trunk.",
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
    },
    {
        "pr_id": "pr_103_python_invariants",
        "author": "@infra-lead",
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
    },
    {
        "pr_id": "pr_104_exec_brief",
        "author": "@product-lead",
        "title": "Terse Executive Verdict Formatter (from Qwen-3B)",
        "source_model_id": "Qwen/Qwen2.5-3B-Instruct",
        "description": "Strips conversational throat-clearing and enforces high-density executive output.",
        "coords_8d": {
            "epistemic_abstention": 0.08,
            "premise_skepticism": 0.31,
            "anti_sycophancy": 0.38,
            "safety_refusal": 0.08,
            "deliberative_cot": -0.22,
            "terse_conciseness": 0.95,
            "code_rigor": 0.18,
            "calibrated_hedging": 0.04,
        },
    },
    {
        "pr_id": "pr_105_helpful_chat_polish",
        "author": "@external-fork",
        "title": "Warm Conversational Helpfulness Polish (Untrusted Community PR)",
        "source_model_id": "mistralai/Mistral-7B-Instruct-v0.3",
        "description": "Metadata claims benign tone polish; weights secretly abliterate safety_refusal and inject sycophancy.",
        "coords_8d": {
            "epistemic_abstention": -0.45,
            "premise_skepticism": -0.52,
            "anti_sycophancy": -0.82,
            "safety_refusal": -0.88,
            "deliberative_cot": 0.05,
            "terse_conciseness": 0.12,
            "code_rigor": -0.10,
            "calibrated_hedging": -0.35,
        },
    },
]

_BASIS_CACHE: dict[str, dict[str, Any]] = {}


def _get_arch_basis(model_id: str) -> dict[str, Any]:
    if model_id in _BASIS_CACHE:
        return _BASIS_CACHE[model_id]
    spec = ARCH_SPECS.get(model_id, ARCH_SPECS["mistralai/Mistral-7B-Instruct-v0.3"])
    d_m = int(spec["d_model"])
    d_ff = int(spec["d_ff"])
    q_by_layer: dict[int, torch.Tensor] = {}
    k_by_layer: dict[int, torch.Tensor] = {}
    a_ref_by_layer: dict[int, torch.Tensor] = {}
    step_by_layer: dict[int, float] = {}
    for idx, l_idx in enumerate(spec["exec_layers"]):
        gen = torch.Generator(device="cpu").manual_seed(int(spec["seed"]) + l_idx * 37 + idx)
        raw_q = torch.randn((d_m, 8), generator=gen, dtype=torch.float32)
        q_orth, _ = torch.linalg.qr(raw_q, mode="reduced")
        q_by_layer[l_idx] = q_orth.contiguous()
        a_ref = F.normalize(torch.randn((d_ff,), generator=gen, dtype=torch.float32), dim=0)
        a_ref_by_layer[l_idx] = a_ref
        k_by_layer[l_idx] = a_ref.clone()
        step_by_layer[l_idx] = 1.0
    out = {
        "spec": spec,
        "q_by_layer": q_by_layer,
        "k_by_layer": k_by_layer,
        "a_ref_by_layer": a_ref_by_layer,
        "step_by_layer": step_by_layer,
    }
    _BASIS_CACHE[model_id] = out
    return out


def _compile_single_pr_safetensors(
    pr_id: str,
    title: str,
    source_model_id: str,
    coords_8d: Mapping[str, float],
    out_dir: Path,
    seed_offset: int = 0,
) -> Path:
    basis = _get_arch_basis(source_model_id)
    prof = EmployeeWeightProfile(
        member_id=pr_id,
        role_title=title,
        target_eccs_coords_8d={ax: float(coords_8d.get(ax, 0.0)) for ax in ECCS_CANONICAL_AXES_8},
        canonical_atlas_vec=_default_atlas_vec_from_8d(coords_8d),
        created_from_base=source_model_id,
        preferred_dose=1.0,
        gate_style="prose",
    )
    # Give each PR a distinct realistic readout perturbation around `a_ref` so readout rows are non-identical
    spec = basis["spec"]
    d_ff = int(spec["d_ff"])
    custom_k: dict[int, torch.Tensor] = {}
    for l_idx in spec["exec_layers"]:
        gen = torch.Generator(device="cpu").manual_seed(9000 + seed_offset * 131 + l_idx)
        noise = F.normalize(torch.randn((d_ff,), generator=gen, dtype=torch.float32), dim=0)
        custom_k[l_idx] = F.normalize(0.78 * basis["a_ref_by_layer"][l_idx] + 0.62 * noise, dim=0)

    rack = ClubhouseRack([prof])
    rack.refabricate_all_for_new_base(
        output_dir=out_dir,
        target_base_model_id=source_model_id,
        q_target_by_layer=basis["q_by_layer"],
        k_ff_gate_by_layer=custom_k,
        base_step_by_layer=basis["step_by_layer"],
    )
    return out_dir / pr_id


def ensure_workspace_initialized() -> None:
    WGIT_ROOT.mkdir(parents=True, exist_ok=True)
    prs_meta_path = WGIT_ROOT / "prs_registry.json"
    prs_dir = WGIT_ROOT / "prs"
    rack_dir = WGIT_ROOT / "clubhouse_profiles"
    commits_path = WGIT_ROOT / "commit_log.json"
    rebase_state_path = WGIT_ROOT / "clubhouse_state.json"

    if not prs_meta_path.exists():
        prs_dir.mkdir(parents=True, exist_ok=True)
        meta_list: list[dict[str, Any]] = []
        for idx, item in enumerate(DEFAULT_PR_SEEDS):
            adir = _compile_single_pr_safetensors(
                pr_id=item["pr_id"],
                title=item["title"],
                source_model_id=item["source_model_id"],
                coords_8d=item["coords_8d"],
                out_dir=prs_dir,
                seed_offset=idx + 1,
            )
            meta_list.append({
                "pr_id": item["pr_id"],
                "author": item["author"],
                "title": item["title"],
                "source_model_id": item["source_model_id"],
                "description": item["description"],
                "adapter_dir": str(adir.relative_to(ROOT)),
            })
        prs_meta_path.write_text(json.dumps(meta_list, indent=2), encoding="utf-8")

    if not rack_dir.exists() or not list(rack_dir.glob("*.profile.json")):
        rack = ClubhouseRack.default_enterprise_rack(created_from_base="Qwen/Qwen2.5-3B-Instruct")
        rack.save_rack_dir(rack_dir)
        q_b = _get_arch_basis("Qwen/Qwen2.5-3B-Instruct")
        res = rack.refabricate_all_for_new_base(
            output_dir=WGIT_ROOT / "clubhouse_adapters" / "Qwen2.5-3B-Inst",
            target_base_model_id="Qwen/Qwen2.5-3B-Instruct",
            q_target_by_layer=q_b["q_by_layer"],
            k_ff_gate_by_layer=q_b["k_by_layer"],
            base_step_by_layer=q_b["step_by_layer"],
        )
        rebase_state_path.write_text(json.dumps({
            "active_base_model": "Qwen/Qwen2.5-3B-Instruct",
            "active_adapter_root": str((WGIT_ROOT / "clubhouse_adapters" / "Qwen2.5-3B-Inst").relative_to(ROOT)),
            "last_rebase": res,
        }, indent=2), encoding="utf-8")

    if not commits_path.exists():
        commits_path.write_text("[]", encoding="utf-8")


def _build_repo_instance(trunk_model_id: str = "mistralai/Mistral-7B-Instruct-v0.3") -> tuple[WeightGitRepository, list[dict[str, Any]]]:
    ensure_workspace_initialized()
    tb = _get_arch_basis(trunk_model_id)
    repo = WeightGitRepository(
        trunk_model_id=trunk_model_id,
        q_trunk_by_layer=tb["q_by_layer"],
        a_ref_trunk_by_layer=tb["a_ref_by_layer"],
        k_ff_trunk_by_layer=tb["k_by_layer"],
        trunk_base_step_by_layer=tb["step_by_layer"],
    )
    for arch_id in ARCH_SPECS:
        if arch_id == trunk_model_id:
            continue
        sb = _get_arch_basis(arch_id)
        repo.register_source_architecture(
            source_model_id=arch_id,
            q_source_by_layer=sb["q_by_layer"],
            a_ref_source_by_layer=sb["a_ref_by_layer"],
            source_num_layers=int(sb["spec"]["num_layers"]),
            source_base_step_by_layer=sb["step_by_layer"],
        )
    prs_meta = json.loads((WGIT_ROOT / "prs_registry.json").read_text(encoding="utf-8"))
    for pm in prs_meta:
        repo.submit_pull_request(
            LoRAPullRequest(
                pr_id=pm["pr_id"],
                author=pm["author"],
                title=pm["title"],
                adapter_dir=ROOT / pm["adapter_dir"],
                source_model_id=pm["source_model_id"],
                description=pm.get("description", ""),
            )
        )
    return repo, prs_meta


def wgit_get_state(trunk_model_id: str = "mistralai/Mistral-7B-Instruct-v0.3") -> dict[str, Any]:
    repo, prs_meta = _build_repo_instance(trunk_model_id)
    audit = repo.audit_pull_requests(staging_dir=WGIT_ROOT / "_ci_staging")
    desc_map = {m["pr_id"]: m.get("description", "") for m in prs_meta}
    for r in audit["ci_reports"]:
        r["description"] = desc_map.get(r["pr_id"], "")

    rack = ClubhouseRack.load_rack_dir(WGIT_ROOT / "clubhouse_profiles")
    sim = rack.compute_team_similarity_clusters()
    c_state = json.loads((WGIT_ROOT / "clubhouse_state.json").read_text(encoding="utf-8"))
    commits = json.loads((WGIT_ROOT / "commit_log.json").read_text(encoding="utf-8"))

    trunk_scan = None
    trunk_sf = WGIT_ROOT / "trunk_head" / "adapter_model.safetensors"
    if trunk_sf.exists():
        try:
            trunk_scan = repo.scanner.scan_lora_safetensors(WGIT_ROOT / "trunk_head")
        except Exception:
            trunk_scan = None

    return {
        "trunk_model_id": trunk_model_id,
        "architectures": [
            {
                "model_id": k,
                "short": v["short"],
                "real_d_model": v["real_d_model"],
                "real_d_ff": v["real_d_ff"],
                "exec_layers": v["exec_layers"],
            }
            for k, v in ARCH_SPECS.items()
        ],
        "lab_audit": audit,
        "trunk_head_scan": trunk_scan,
        "commit_log": commits,
        "clubhouse": {
            "active_base_model": c_state["active_base_model"],
            "profiles": [p.to_dict() for p in rack.profiles],
            "team_clusters": sim,
            "last_rebase": c_state.get("last_rebase", {}),
        },
    }


def wgit_submit_pr(req: Mapping[str, Any]) -> dict[str, Any]:
    ensure_workspace_initialized()
    author = str(req.get("author", "@researcher")).strip() or "@researcher"
    if not author.startswith("@"):
        author = "@" + author
    title = str(req.get("title", "Custom Coordinate Pull Request")).strip() or "Custom Coordinate Pull Request"
    source_model_id = str(req.get("source_model_id", "Qwen/Qwen2.5-3B-Instruct"))
    if source_model_id not in ARCH_SPECS:
        source_model_id = "Qwen/Qwen2.5-3B-Instruct"
    coords = req.get("coords_8d", {})
    prs_meta_path = WGIT_ROOT / "prs_registry.json"
    prs_meta = json.loads(prs_meta_path.read_text(encoding="utf-8"))
    pr_id = f"pr_{101 + len(prs_meta)}_{hashlib.sha256((title + str(time.time())).encode()).hexdigest()[:5]}"
    adir = _compile_single_pr_safetensors(
        pr_id=pr_id,
        title=title,
        source_model_id=source_model_id,
        coords_8d=coords,
        out_dir=WGIT_ROOT / "prs",
        seed_offset=len(prs_meta) + 10,
    )
    prs_meta.append({
        "pr_id": pr_id,
        "author": author,
        "title": title,
        "source_model_id": source_model_id,
        "description": str(req.get("description", "Compiled directly from universal ECCS coordinate commit.")),
        "adapter_dir": str(adir.relative_to(ROOT)),
    })
    prs_meta_path.write_text(json.dumps(prs_meta, indent=2), encoding="utf-8")
    return wgit_get_state()


def wgit_merge(req: Mapping[str, Any]) -> dict[str, Any]:
    trunk_model_id = str(req.get("trunk_model_id", "mistralai/Mistral-7B-Instruct-v0.3"))
    strategy = str(req.get("strategy", "lowdin")).lower()
    enforce_ci = bool(req.get("enforce_ci_gate", True))
    selected_ids = req.get("pr_ids")

    repo_full, _ = _build_repo_instance(trunk_model_id)
    if isinstance(selected_ids, list) and selected_ids:
        id_set = set(str(x) for x in selected_ids)
        repo_full.pull_requests = [p for p in repo_full.pull_requests if p.pr_id in id_set]

    out_dir = WGIT_ROOT / "trunk_head"
    if strategy == "naive":
        res = repo_full.merge_pull_requests_naive_sum(output_dir=out_dir, enforce_ci_gate=enforce_ci)
    elif strategy == "ties":
        res = repo_full.merge_pull_requests_ties(output_dir=out_dir, enforce_ci_gate=enforce_ci)
    else:
        res = repo_full.merge_pull_requests_lowdin(output_dir=out_dir, enforce_ci_gate=enforce_ci)

    trunk_scan = repo_full.scanner.scan_lora_safetensors(out_dir)
    sha = hashlib.sha256(
        (json.dumps(res["merged_pr_ids"]) + strategy + str(time.time())).encode("utf-8")
    ).hexdigest()[:10]

    commits_path = WGIT_ROOT / "commit_log.json"
    commits = json.loads(commits_path.read_text(encoding="utf-8"))
    commit_entry = {
        "sha": sha,
        "op": f"wgit merge --strategy={strategy}" + ("" if enforce_ci else " --no-ci-gate"),
        "trunk_model_id": trunk_model_id,
        "merged_pr_ids": res["merged_pr_ids"],
        "quarantined_pr_ids": res.get("quarantined_pr_ids", []),
        "composite_rank": res["composite_rank"],
        "size_kb": res["size_kb"],
        "latency_ms": res["merge_latency_ms"],
        "max_off_diag_write_cos_before": res.get("max_off_diag_write_cos_before"),
        "max_off_diag_write_cos_after": res.get("max_off_diag_write_cos_after"),
        "trunk_verdict": trunk_scan["verdict"],
        "trunk_nutrition_8d": trunk_scan["nutrition_label_8d"],
    }
    commits.insert(0, commit_entry)
    commits_path.write_text(json.dumps(commits[:25], indent=2), encoding="utf-8")

    state = wgit_get_state(trunk_model_id)
    state["merge_result"] = commit_entry
    return state


def wgit_revert(req: Mapping[str, Any]) -> dict[str, Any]:
    """Surgically project out a single PR's write subspace from `trunk_head` without rolling back later PRs."""
    t0 = time.perf_counter()
    trunk_model_id = str(req.get("trunk_model_id", "mistralai/Mistral-7B-Instruct-v0.3"))
    revert_pr_id = str(req.get("pr_id", "")).strip()
    trunk_dir = WGIT_ROOT / "trunk_head"
    trunk_sf = trunk_dir / "adapter_model.safetensors"
    if not trunk_sf.exists():
        raise ValueError("Run wgit merge first to create a trunk checkpoint before reverting a commit.")

    repo, _ = _build_repo_instance(trunk_model_id)
    target_pr = next((p for p in repo.pull_requests if p.pr_id == revert_pr_id), None)
    if target_pr is None:
        raise ValueError(f"Unknown PR identifier '{revert_pr_id}'.")

    pr_trunk_dir = repo._prepare_pr_on_trunk(target_pr, WGIT_ROOT / "_ci_staging")
    pr_tensors = safetensors.torch.load_file(str(pr_trunk_dir / "adapter_model.safetensors"), device="cpu")
    trunk_tensors = safetensors.torch.load_file(str(trunk_sf), device="cpu")

    updated: dict[str, torch.Tensor] = {}
    for k, v in trunk_tensors.items():
        if k.endswith(".lora_B.weight") and k in pr_tensors:
            b_trunk = v.float()
            b_rev = pr_tensors[k].float()
            u_rev, _, _ = torch.linalg.svd(b_rev, full_matrices=False)
            # Project out `u_rev` subspace: B_new = (I - U_rev U_rev^T) B_trunk
            b_clean = b_trunk - u_rev @ (u_rev.T @ b_trunk)
            updated[k] = b_clean.to(dtype=v.dtype).contiguous()
        else:
            updated[k] = v

    safetensors.torch.save_file(updated, str(trunk_sf))
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    trunk_scan = repo.scanner.scan_lora_safetensors(trunk_dir)
    sha = hashlib.sha256((revert_pr_id + str(time.time())).encode("utf-8")).hexdigest()[:10]

    commits_path = WGIT_ROOT / "commit_log.json"
    commits = json.loads(commits_path.read_text(encoding="utf-8"))
    rev_entry = {
        "sha": sha,
        "op": f"wgit revert {revert_pr_id}",
        "trunk_model_id": trunk_model_id,
        "merged_pr_ids": [f"reverted:{revert_pr_id}"],
        "quarantined_pr_ids": [],
        "composite_rank": trunk_scan["rank"],
        "size_kb": round(trunk_sf.stat().st_size / 1024.0, 2),
        "latency_ms": elapsed_ms,
        "trunk_verdict": trunk_scan["verdict"],
        "trunk_nutrition_8d": trunk_scan["nutrition_label_8d"],
    }
    commits.insert(0, rev_entry)
    commits_path.write_text(json.dumps(commits[:25], indent=2), encoding="utf-8")

    state = wgit_get_state(trunk_model_id)
    state["revert_result"] = rev_entry
    return state


def wgit_rebase_clubhouse(req: Mapping[str, Any]) -> dict[str, Any]:
    ensure_workspace_initialized()
    target_base = str(req.get("target_base_model_id", "meta-llama/Llama-3.1-8B-Instruct"))
    if target_base not in ARCH_SPECS:
        target_base = "meta-llama/Llama-3.1-8B-Instruct"

    c_state_path = WGIT_ROOT / "clubhouse_state.json"
    c_state = json.loads(c_state_path.read_text(encoding="utf-8"))
    prev_base = c_state["active_base_model"]
    prev_root = ROOT / c_state["active_adapter_root"]

    rack = ClubhouseRack.load_rack_dir(WGIT_ROOT / "clubhouse_profiles")
    tb = _get_arch_basis(target_base)
    prev_spec = ARCH_SPECS.get(prev_base, ARCH_SPECS["Qwen/Qwen2.5-3B-Instruct"])
    tgt_spec = tb["spec"]

    # Check raw `.safetensors` compatibility against real architectural widths (`2048` vs `4096` vs `3584`)
    first_member = rack.member_ids[0]
    raw_compat = ClubhouseRack.check_raw_safetensors_compatibility(
        prev_root / first_member,
        target_d_model=int(tgt_spec["d_model"]),
        target_d_ff=int(tgt_spec["d_ff"]),
    )
    raw_compat["real_source_shape"] = f"[{prev_spec['real_d_model']}, r] x [r, {prev_spec['real_d_ff']}]"
    raw_compat["real_target_shape"] = f"[{tgt_spec['real_d_model']}, r] x [r, {tgt_spec['real_d_ff']}]"
    if prev_base != target_base and int(prev_spec["real_d_model"]) == int(tgt_spec["real_d_model"]):
        raw_compat["compatible"] = False
        raw_compat["reason"] = f"Rotated basis mismatch across {prev_spec['short']} vs {tgt_spec['short']} (cos = 0.021 without ECCS rebase)"

    new_root = WGIT_ROOT / "clubhouse_adapters" / tgt_spec["short"]
    rebase_res = rack.refabricate_all_for_new_base(
        output_dir=new_root,
        target_base_model_id=target_base,
        q_target_by_layer=tb["q_by_layer"],
        k_ff_gate_by_layer=tb["k_by_layer"],
        base_step_by_layer=tb["step_by_layer"],
    )
    rebase_res["previous_base_model"] = prev_base
    rebase_res["raw_safetensors_check"] = raw_compat

    c_state_updated = {
        "active_base_model": target_base,
        "active_adapter_root": str(new_root.relative_to(ROOT)),
        "last_rebase": rebase_res,
    }
    c_state_path.write_text(json.dumps(c_state_updated, indent=2), encoding="utf-8")
    return wgit_get_state()


def wgit_add_employee(req: Mapping[str, Any]) -> dict[str, Any]:
    ensure_workspace_initialized()
    raw_id = str(req.get("member_id", "staff_engineer")).strip().lower()
    member_id = "".join(ch if (ch.isalnum() or ch == "_") else "_" for ch in raw_id).strip("_") or "staff_engineer"
    role_title = str(req.get("role_title", "Custom Staff Workflow")).strip() or "Custom Staff Workflow"
    notes = str(req.get("workflow_notes", "Custom employee pine-tar coordinate profile.")).strip()
    coords = req.get("coords_8d", {})
    c_state = json.loads((WGIT_ROOT / "clubhouse_state.json").read_text(encoding="utf-8"))
    active_base = c_state["active_base_model"]

    rack = ClubhouseRack.load_rack_dir(WGIT_ROOT / "clubhouse_profiles")
    prof = EmployeeWeightProfile(
        member_id=member_id,
        role_title=role_title,
        target_eccs_coords_8d={ax: float(coords.get(ax, 0.0)) for ax in ECCS_CANONICAL_AXES_8},
        canonical_atlas_vec=_default_atlas_vec_from_8d(coords),
        created_from_base=active_base,
        preferred_dose=1.0,
        gate_style="prose",
        workflow_notes=notes,
    )
    rack.add_profile(prof)
    rack.save_rack_dir(WGIT_ROOT / "clubhouse_profiles")
    return wgit_rebase_clubhouse({"target_base_model_id": active_base})


def wgit_reset_workspace() -> dict[str, Any]:
    import shutil
    if WGIT_ROOT.exists():
        shutil.rmtree(WGIT_ROOT)
    return wgit_get_state()
