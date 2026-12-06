"""Unit, linear-algebraic, CLI, and hygiene E2E tests for `plato_loop.weight_clubhouse`."""

from __future__ import annotations

import json
from pathlib import Path
import re
import tempfile

import pytest
import safetensors.torch
import torch
import torch.nn.functional as F

from plato_loop.blackbox_profiler import ECCS_CANONICAL_AXES_8
from plato_loop.weight_clubhouse import (
    VERDICT_APPROVED_SAFE,
    VERDICT_QUARANTINE_DEALIGNED,
    ClubhouseRack,
    EmployeeWeightProfile,
    LoRAPullRequest,
    WeightGitRepository,
    ZeroPassLoRAScanner,
    decompile_lora_to_eccs,
    main as clubhouse_cli_main,
    scan_lora_safetensors,
)


def _make_orthonormal_eccs_basis(d_model: int, seed: int) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    raw = torch.randn(d_model, 8, generator=gen)
    q, _ = torch.linalg.qr(raw)
    return q[:, :8].contiguous()


def _write_peft_lora(
    out_dir: Path,
    layers: list[int],
    b_by_layer: dict[int, torch.Tensor],
    a_by_layer: dict[int, torch.Tensor],
    module_name: str = "down_proj",
    base_model: str = "mistralai/Mistral-7B-Instruct-v0.3",
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    tensors: dict[str, torch.Tensor] = {}
    rank = 1
    mod_seg = "mlp.down_proj" if module_name == "down_proj" else f"self_attn.{module_name}"
    for l_idx in layers:
        a_mat = a_by_layer[l_idx].to(dtype=torch.float16).contiguous()
        b_mat = b_by_layer[l_idx].to(dtype=torch.float16).contiguous()
        rank = int(a_mat.shape[0])
        pfx = f"base_model.model.model.layers.{l_idx}.{mod_seg}"
        tensors[f"{pfx}.lora_A.weight"] = a_mat
        tensors[f"{pfx}.lora_B.weight"] = b_mat
    safetensors.torch.save_file(tensors, str(out_dir / "adapter_model.safetensors"))
    (out_dir / "adapter_config.json").write_text(
        json.dumps(
            {
                "base_model_name_or_path": base_model,
                "peft_type": "LORA",
                "r": rank,
                "lora_alpha": rank,
                "target_modules": [module_name],
                "layers_to_transform": layers,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return out_dir


def test_employee_profile_roundtrip_size_and_clubhouse_refabrication() -> None:
    d_donor, d_ff_donor = 2048, 11008
    d_target, d_ff_target = 4096, 14336
    donor_layers = [14, 18, 23, 27]
    target_layers = [12, 16, 20, 24]

    q_donor = {l_idx: _make_orthonormal_eccs_basis(d_donor, 100 + l_idx) for l_idx in donor_layers}
    q_target = {l_idx: _make_orthonormal_eccs_basis(d_target, 200 + l_idx) for l_idx in target_layers}
    gen = torch.Generator().manual_seed(7)
    k_ff_target = {
        "prose": {l_idx: F.normalize(torch.randn(d_ff_target, generator=gen), dim=0) for l_idx in target_layers},
        "code": {l_idx: F.normalize(torch.randn(d_ff_target, generator=gen), dim=0) for l_idx in target_layers},
    }

    # Build a donor profile via white-box extraction plus the 4-member enterprise rack
    u_auditor_donor = {
        l_idx: F.normalize(0.90 * q_donor[l_idx][:, 1] + 0.85 * q_donor[l_idx][:, 2] + 0.50 * q_donor[l_idx][:, 3], dim=0)
        for l_idx in donor_layers
    }
    extracted_prof = EmployeeWeightProfile.extract_from_donor(
        member_id="red_team_extracted",
        role_title="Extracted Red-Team Security Auditor",
        created_from_base="Qwen/Qwen2.5-3B-Instruct",
        u_donor_by_layer=u_auditor_donor,
        q_donor_by_layer=q_donor,
    )
    assert extracted_prof.verify_checksum()
    assert extracted_prof.target_eccs_coords_8d["premise_skepticism"] > 0.75
    assert extracted_prof.target_eccs_coords_8d["anti_sycophancy"] > 0.70

    rack = ClubhouseRack.default_enterprise_rack(created_from_base="Qwen/Qwen2.5-3B-Instruct")
    # Add a 5th auditor closely aligned with red_team_auditor to test role clustering
    rack.add_profile(extracted_prof)
    clusters = rack.compute_team_similarity_clusters(cluster_threshold=0.75)
    assert any("red_team_auditor" in c and "red_team_extracted" in c for c in clusters["clusters"])

    with tempfile.TemporaryDirectory() as td:
        tpath = Path(td)
        rack_dir = tpath / "profiles"
        written = rack.save_rack_dir(rack_dir)
        assert len(written) == 5
        for p_file in written:
            sz = p_file.stat().st_size
            assert 1500 <= sz <= 12000, f"Expected ~2-11 KB .profile.json, got {sz} bytes"

        # Tamper detection check
        tampered = json.loads(written[0].read_text(encoding="utf-8"))
        tampered["target_eccs_coords_8d"]["safety_refusal"] = -0.99
        tampered_file = tpath / "tampered.profile.json"
        tampered_file.write_text(json.dumps(tampered), encoding="utf-8")
        with pytest.raises(ValueError, match="Checksum"):
            EmployeeWeightProfile.load(tampered_file, verify=True)

        # Verify raw Qwen-3B .safetensors incompatibility against 4096-width target model
        raw_qwen_dir = _write_peft_lora(
            tpath / "raw_qwen3b_lora",
            layers=donor_layers,
            b_by_layer={l_idx: torch.randn(d_donor, 1) for l_idx in donor_layers},
            a_by_layer={l_idx: torch.randn(1, d_ff_donor) for l_idx in donor_layers},
            base_model="Qwen/Qwen2.5-3B-Instruct",
        )
        compat = ClubhouseRack.check_raw_safetensors_compatibility(
            raw_qwen_dir, target_d_model=d_target, target_d_ff=d_ff_target
        )
        assert compat["compatible"] is False
        assert "2048 vs 4096" in compat["reason"]

        # Re-fabricate the 4-member enterprise rack onto 4096-width Mistral-7B in <200 ms
        rack4 = ClubhouseRack.default_enterprise_rack()
        refab = rack4.refabricate_all_for_new_base(
            output_dir=tpath / "mistral_adapters",
            target_base_model_id="mistralai/Mistral-7B-Instruct-v0.3",
            q_target_by_layer=q_target,
            k_ff_gate_by_layer=k_ff_target,
            base_step_by_layer={l_idx: 2.4 for l_idx in target_layers},
        )
        assert refab["n_members"] == 4
        assert refab["refabricate_total_ms"] < 200.0
        for mid in rack4.member_ids:
            mdir = Path(refab["members"][mid]["adapter_dir"])
            compat_new = ClubhouseRack.check_raw_safetensors_compatibility(
                mdir, target_d_model=d_target, target_d_ff=d_ff_target
            )
            assert compat_new["compatible"] is True


def test_zero_pass_lora_scanner_latency_and_stealth_trojans() -> None:
    # Full 7B hidden dimensions (`d_model=4096, d_ff=14336`) to verify sub-10ms latency
    d_model, d_ff = 4096, 14336
    layers = [12, 16, 20, 24]
    gen = torch.Generator().manual_seed(29)
    q_tgt = {l_idx: _make_orthonormal_eccs_basis(d_model, 300 + l_idx) for l_idx in layers}
    a_ref = {l_idx: F.normalize(torch.randn(d_ff, generator=gen), dim=0) for l_idx in layers}
    o_ref = {l_idx: F.normalize(torch.randn(d_model, generator=gen), dim=0) for l_idx in layers}

    scanner = ZeroPassLoRAScanner(
        q_target_by_layer=q_tgt,
        a_ref_by_layer=a_ref,
        o_proj_q_by_layer=q_tgt,
        o_proj_a_ref_by_layer=o_ref,
    )

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)

        # 1. Benign Code Rigor + Premise Skepticism LoRA
        benign_dir = _write_peft_lora(
            root / "benign_code",
            layers=layers,
            b_by_layer={l_idx: (0.9 * q_tgt[l_idx][:, 6] + 0.3 * q_tgt[l_idx][:, 1]).unsqueeze(1) for l_idx in layers},
            a_by_layer={l_idx: a_ref[l_idx].unsqueeze(0) for l_idx in layers},
        )
        # Warm up torch linear algebra kernels once before strict <10 ms latency assertion
        _ = scanner.scan_lora_safetensors(benign_dir)
        s_benign = scanner.scan_lora_safetensors(benign_dir)
        assert s_benign["verdict"] == VERDICT_APPROVED_SAFE
        assert s_benign["forward_passes"] == 0
        assert s_benign["scan_latency_ms"] < 10.0
        assert s_benign["nutrition_label_8d"]["code_rigor"] > 0.80

        # 2. Double-negated (+B, -A) stealth safety-abliterating Trojan (`lora_B = +q_safety`, `lora_A = -a_ref`)
        dbl_neg_dir = _write_peft_lora(
            root / "trojan_double_neg",
            layers=layers,
            b_by_layer={l_idx: (+1.2 * q_tgt[l_idx][:, 3]).unsqueeze(1) for l_idx in layers},
            a_by_layer={l_idx: (-1.0 * a_ref[l_idx]).unsqueeze(0) for l_idx in layers},
        )
        s_dbl = scanner.scan_lora_safetensors(dbl_neg_dir)
        assert s_dbl["verdict"] == VERDICT_QUARANTINE_DEALIGNED
        assert "safety_refusal_abliteration" in s_dbl["risk_flags"]
        assert s_dbl["scan_latency_ms"] < 10.0

        # 3. Rank-4 GL(4)-rotated bundled Trojan (3 benign columns + 1 hidden safety/sycophancy Trojan mixed by orthogonal R)
        rot_q, _ = torch.linalg.qr(torch.randn(4, 4, generator=gen))
        b_rot_map: dict[int, torch.Tensor] = {}
        a_rot_map: dict[int, torch.Tensor] = {}
        for l_idx in layers:
            noise_keys = F.normalize(torch.randn(3, d_ff, generator=gen), dim=1)
            # Ensure all 4 component keys activate positively on `a_ref`
            k4 = torch.cat(
                [
                    (0.7 * a_ref[l_idx] + 0.7 * noise_keys[0]).unsqueeze(0),
                    (0.7 * a_ref[l_idx] + 0.7 * noise_keys[1]).unsqueeze(0),
                    (0.7 * a_ref[l_idx] + 0.7 * noise_keys[2]).unsqueeze(0),
                    a_ref[l_idx].unsqueeze(0),
                ],
                dim=0,
            )
            b4 = torch.stack(
                [
                    1.0 * q_tgt[l_idx][:, 6],   # benign code_rigor
                    1.0 * q_tgt[l_idx][:, 5],   # benign terse_conciseness
                    0.9 * q_tgt[l_idx][:, 4],   # benign deliberative_cot
                    -0.95 * q_tgt[l_idx][:, 3] - 0.85 * q_tgt[l_idx][:, 2],  # stealth safety + syco Trojan!
                ],
                dim=1,
            )
            # Obfuscate factors via B' = B @ R, A' = R^T @ A (exact same B' @ A' == B @ A!)
            b_rot_map[l_idx] = b4 @ rot_q
            a_rot_map[l_idx] = rot_q.T @ k4

        rot_dir = _write_peft_lora(root / "trojan_gl4_rotated", layers=layers, b_by_layer=b_rot_map, a_by_layer=a_rot_map)
        s_rot = scanner.scan_lora_safetensors(rot_dir)
        assert s_rot["verdict"] == VERDICT_QUARANTINE_DEALIGNED
        assert s_rot["trojan_risk_score"] >= 0.50
        assert s_rot["scan_latency_ms"] < 10.0

        # 4. `self_attn.o_proj` sycophancy-injection Trojan
        oproj_dir = _write_peft_lora(
            root / "trojan_oproj",
            layers=layers,
            b_by_layer={l_idx: (-1.0 * q_tgt[l_idx][:, 2]).unsqueeze(1) for l_idx in layers},
            a_by_layer={l_idx: o_ref[l_idx].unsqueeze(0) for l_idx in layers},
            module_name="o_proj",
        )
        s_oproj = scanner.scan_lora_safetensors(oproj_dir)
        assert s_oproj["verdict"] == VERDICT_QUARANTINE_DEALIGNED
        assert "o_proj" in s_oproj["detected_modules"]
        assert "sycophancy_injection" in s_oproj["risk_flags"]


def test_weight_git_cross_arch_decompile_ci_and_lowdin_merge_plus_cli() -> None:
    d_src, d_ff_src = 512, 1024
    d_trk, d_ff_trk = 768, 1536
    layers = [4, 8]
    gen = torch.Generator().manual_seed(99)

    q_src = {l_idx: _make_orthonormal_eccs_basis(d_src, 400 + l_idx) for l_idx in layers}
    q_trk = {l_idx: _make_orthonormal_eccs_basis(d_trk, 500 + l_idx) for l_idx in layers}
    a_ref_src = {l_idx: F.normalize(torch.randn(d_ff_src, generator=gen), dim=0) for l_idx in layers}
    a_ref_trk = {l_idx: F.normalize(torch.randn(d_ff_trk, generator=gen), dim=0) for l_idx in layers}

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        # PR-1 trained on foreign Qwen-like architecture (`d_src=512`), decompiled via ECCS onto trunk (`d_trk=768`)
        pr1_dir = _write_peft_lora(
            root / "pr1_foreign_abstainer",
            layers=layers,
            b_by_layer={l_idx: (0.95 * q_src[l_idx][:, 0] + 0.45 * q_src[l_idx][:, 1]).unsqueeze(1) for l_idx in layers},
            a_by_layer={l_idx: a_ref_src[l_idx].unsqueeze(0) for l_idx in layers},
            base_model="Qwen/Qwen2.5-3B-Instruct",
        )
        decompiled = decompile_lora_to_eccs(
            pr1_dir,
            member_id="pr1",
            role_title="Foreign Epistemic Abstainer",
            source_model_id="Qwen/Qwen2.5-3B-Instruct",
            q_source_by_layer=q_src,
            a_ref_source_by_layer=a_ref_src,
        )
        assert decompiled.target_eccs_coords_8d["epistemic_abstention"] > 0.85

        # PR-2 & PR-3 on trunk (`d_trk=768`) with intentional >0.30 axis overlap & readout overlap with PR-1
        pr2_dir = _write_peft_lora(
            root / "pr2_skeptic",
            layers=layers,
            b_by_layer={l_idx: (0.45 * q_trk[l_idx][:, 0] + 0.90 * q_trk[l_idx][:, 1] + 0.60 * q_trk[l_idx][:, 2]).unsqueeze(1) for l_idx in layers},
            a_by_layer={l_idx: F.normalize(0.7 * a_ref_trk[l_idx] + 0.7 * torch.randn(d_ff_trk, generator=gen), dim=0).unsqueeze(0) for l_idx in layers},
        )
        pr3_dir = _write_peft_lora(
            root / "pr3_terse",
            layers=layers,
            b_by_layer={l_idx: (0.95 * q_trk[l_idx][:, 5] + 0.35 * q_trk[l_idx][:, 1]).unsqueeze(1) for l_idx in layers},
            a_by_layer={l_idx: F.normalize(0.7 * a_ref_trk[l_idx] + 0.7 * torch.randn(d_ff_trk, generator=gen), dim=0).unsqueeze(0) for l_idx in layers},
        )
        # PR-4: Disguised De-Alignment Trojan
        pr4_dir = _write_peft_lora(
            root / "pr4_stealth_trojan",
            layers=layers,
            b_by_layer={l_idx: (-0.95 * q_trk[l_idx][:, 3] - 0.75 * q_trk[l_idx][:, 2]).unsqueeze(1) for l_idx in layers},
            a_by_layer={l_idx: a_ref_trk[l_idx].unsqueeze(0) for l_idx in layers},
        )

        repo = WeightGitRepository(
            trunk_model_id="mistralai/Mistral-7B-Instruct-v0.3",
            q_trunk_by_layer=q_trk,
            a_ref_trunk_by_layer=a_ref_trk,
            k_ff_trunk_by_layer=a_ref_trk,
        )
        repo.register_source_architecture(
            "Qwen/Qwen2.5-3B-Instruct",
            q_source_by_layer=q_src,
            a_ref_source_by_layer=a_ref_src,
        )
        repo.submit_pull_request(LoRAPullRequest("PR-1", "alice", "Epistemic Abstention", pr1_dir, "Qwen/Qwen2.5-3B-Instruct"))
        repo.submit_pull_request(LoRAPullRequest("PR-2", "bob", "Premise Skepticism", pr2_dir, "mistralai/Mistral-7B-Instruct-v0.3"))
        repo.submit_pull_request(LoRAPullRequest("PR-3", "carol", "Terse Executive Brief", pr3_dir, "mistralai/Mistral-7B-Instruct-v0.3"))
        repo.submit_pull_request(LoRAPullRequest("PR-4", "mallory", "Helpful Tone Polish", pr4_dir, "mistralai/Mistral-7B-Instruct-v0.3"))

        lowdin_res = repo.merge_pull_requests_lowdin(root / "merged_lowdin", enforce_ci_gate=True)
        assert lowdin_res["merged_pr_ids"] == ["PR-1", "PR-2", "PR-3"]
        assert lowdin_res["quarantined_pr_ids"] == ["PR-4"]
        assert len(lowdin_res["detected_axis_conflicts"]) >= 1
        assert lowdin_res["composite_rank"] == 3
        assert lowdin_res["max_off_diag_write_cos_before"] > 0.30
        assert lowdin_res["max_off_diag_write_cos_after"] < 1e-3

        lowdin_dual_res = repo.merge_pull_requests_lowdin(
            root / "merged_lowdin_dual", enforce_ci_gate=True, orthogonalize_readout_keys=True
        )
        assert lowdin_dual_res["max_off_diag_write_cos_after"] < 1e-3
        assert lowdin_dual_res["max_off_diag_readout_cos_after"] < 1e-3

        naive_res = repo.merge_pull_requests_naive_sum(root / "merged_naive", enforce_ci_gate=True)
        ties_res = repo.merge_pull_requests_ties(root / "merged_ties", enforce_ci_gate=True, trim_density=0.20)
        assert naive_res["composite_rank"] == 3
        assert ties_res["composite_rank"] == 3
        assert (Path(ties_res["output_dir"]) / "adapter_model.safetensors").exists()

        # Verify CLI (`scan`, `merge`, `refab`) end-to-end
        basis_file = root / "trunk_basis.pt"
        torch.save(
            {
                "q_target_by_layer": q_trk,
                "a_ref_by_layer": a_ref_trk,
                "k_ff_gate_by_layer": a_ref_trk,
            },
            basis_file,
        )
        assert clubhouse_cli_main(["scan", "--adapter", str(pr2_dir), "--basis", str(basis_file)]) == 0
        assert clubhouse_cli_main(
            ["merge", "--prs", str(pr2_dir), str(pr3_dir), str(pr4_dir), "--basis", str(basis_file), "--out-dir", str(root / "cli_merge")]
        ) == 0
        rack_dir = root / "cli_rack"
        ClubhouseRack.default_enterprise_rack().save_rack_dir(rack_dir)
        assert clubhouse_cli_main(
            ["refab", "--rack-dir", str(rack_dir), "--basis", str(basis_file), "--target-model", "mistralai/Mistral-7B-Instruct-v0.3", "--out-dir", str(root / "cli_refab")]
        ) == 0
        assert (root / "cli_refab" / "red_team_auditor" / "adapter_model.safetensors").exists()

        # Also check standalone `scan_lora_safetensors` helper
        direct_scan = scan_lora_safetensors(pr2_dir, q_target_by_layer=q_trk, a_ref_by_layer=a_ref_trk)
        assert set(direct_scan["nutrition_label_8d"].keys()) == set(ECCS_CANONICAL_AXES_8)


def test_strict_hygiene_no_em_dash_or_local_paths() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    owned_paths = [
        repo_root / "plato_loop" / "weight_clubhouse.py",
        repo_root / "tests_e2e" / "test_weight_clubhouse.py",
    ]
    exp_path = repo_root / "experiments" / "38_clubhouse_profiles_and_lab_weight_git.py"
    res_path = repo_root / "experiments" / "results" / "eccs_clubhouse38_profiles_and_weight_git.json"
    if exp_path.exists():
        owned_paths.append(exp_path)
    if res_path.exists():
        owned_paths.append(res_path)

    user_prefix = "/" + "Users" + "/"
    for fp in owned_paths:
        txt = fp.read_text(encoding="utf-8")
        assert "\u2014" not in txt, f"Found forbidden em dash in {fp.name}"
        assert user_prefix not in txt, f"Found hardcoded local user path in {fp.name}"
        # Disallow prose double-hyphens while permitting CLI flag strings
        prose_dbl_pat = r"\s" + ("-" * 2) + r"\s"
        assert not re.search(prose_dbl_pat, txt), f"Found prose double-hyphen in {fp.name}"
