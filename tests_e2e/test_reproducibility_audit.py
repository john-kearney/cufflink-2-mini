"""E2E verification of ECCS v5.0 Full-Corpus Reproducibility & Out-of-Basis Audit Suite."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

from plato_loop.adk import write_agent_discovery_files

ROOT = Path(__file__).resolve().parents[1]


def test_reproducibility_audit_and_full_corpus_verifier(tmp_path: Path) -> None:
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

    prior = json.loads((tmp_path / "prior_work_matrix.json").read_text(encoding="utf-8"))
    assert len(prior["prior_research_programs_7"]) == 7
    assert len(prior["out_of_basis_causal_proofs_5"]) == 8

    audit = json.loads((tmp_path / "audit_manifest.json").read_text(encoding="utf-8"))
    assert audit["corpus_scale_summary"]["total_raw_json_ledgers"] >= 69
    assert audit["corpus_scale_summary"]["indexed_public_sae_vectors"] == 49152
    assert len(audit["out_of_basis_causal_proofs_5"]) == 8
    assert len(audit["recorded_negative_boundaries_6"]) == 9

    conj = json.loads((tmp_path / "conjectures.json").read_text(encoding="utf-8"))
    assert len(conj["conjectures_6"]) == 6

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
    assert "32/32 full-corpus checks passed" in proc.stdout
