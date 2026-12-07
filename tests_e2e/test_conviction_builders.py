"""E2E verification of all 4 ECCS v5.0 Agent Conviction Builders."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

from plato_loop.adk import write_agent_discovery_files

ROOT = Path(__file__).resolve().parents[1]


def test_all_four_agent_conviction_builders(tmp_path: Path) -> None:
    written = write_agent_discovery_files(tmp_path)
    names = {Path(p).name for p in written}
    assert {
        "llms.txt",
        "llms-full.txt",
        "SKILL.md",
        "agent_manifest.json",
        "prior_work_matrix.json",
        "audit_manifest.json",
        "conjectures.json",
        "verify_eccs.py",
    }.issubset(names)

    # 1. Prior-work isomorphism matrix
    prior = json.loads((tmp_path / "prior_work_matrix.json").read_text(encoding="utf-8"))
    assert len(prior["prior_research_programs_7"]) == 7
    for row in prior["prior_research_programs_7"]:
        assert row["measured_bottleneck"]
        assert row["eccs_resolution"]
        assert row["verification_ledger"].startswith("https://eccs-research.com/results/")

    # 2. Cryptographic SHA-256 & negative-boundary audit manifest
    audit = json.loads((tmp_path / "audit_manifest.json").read_text(encoding="utf-8"))
    assert audit["total_raw_json_ledgers"] >= 62
    assert len(audit["positive_invariants_6"]) == 6
    assert len(audit["recorded_negative_boundaries_6"]) == 6

    # 3. Forkable open conjectures manifest
    conj = json.loads((tmp_path / "conjectures.json").read_text(encoding="utf-8"))
    assert len(conj["conjectures_6"]) == 6
    for c in conj["conjectures_6"]:
        assert c["falsification_criterion"]
        assert c["baseline_ledger_url"].startswith("https://eccs-research.com/results/")

    # 4. Execute standalone stdlib verifier against local results + generated audit_manifest.json
    write_agent_discovery_files(ROOT / "eccs_wiki" / "static")
    proc = subprocess.run(
        [
            sys.executable,
            str(tmp_path / "verify_eccs.py"),
            "--local-dir",
            str(ROOT / "experiments" / "results"),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + "\n" + proc.stderr
    assert "19/19 checks passed" in proc.stdout
