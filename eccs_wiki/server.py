"""Local HTTP server, asset bridge & live Black-Box Rosetta API proxy for ECCS Wiki."""

from __future__ import annotations

import argparse
import json
import mimetypes
import os
from functools import partial
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parents[1]
STATIC_DIR = Path(__file__).resolve().parent / "static"
ALLOW_LOCAL_EXEC = True


class ECCSWikiHandler(SimpleHTTPRequestHandler):
    def _serve_repo_asset(self, folder: Path, rel_name: str) -> None:
        safe_name = Path(unquote(rel_name)).name
        target = (folder / safe_name).resolve()
        if not target.exists() or not target.is_file() or folder.resolve() not in target.parents:
            self._send_json({"error": f"Asset not found: {safe_name}"}, status=404)
            return
        ctype, _ = mimetypes.guess_type(str(target))
        data = target.read_bytes()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", ctype or "application/octet-stream")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:
        clean_path = self.path.split("?", 1)[0]
        if clean_path == "/api/atlas":
            from eccs_wiki.build_wiki_data import build_atlas_bundle
            payload = json.dumps(build_atlas_bundle()).encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(payload_len := len(payload)))
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            self.wfile.write(payload)
            return
        if clean_path == "/api/wgit/state":
            try:
                from eccs_wiki.wgit_service import wgit_get_state
                self._send_json(wgit_get_state())
            except Exception as exc:
                self._send_json({"error": f"WeightGit state failed: {exc}"}, status=500)
            return
        if clean_path in (
            "/llms.txt",
            "/llms-full.txt",
            "/SKILL.md",
            "/agent_manifest.json",
            "/verify_eccs.py",
            "/audit_manifest.json",
            "/prior_work_matrix.json",
            "/conjectures.json",
        ):
            fname = clean_path.lstrip("/")
            cand = STATIC_DIR / fname
            if not cand.exists():
                cand = ROOT / fname
            if not cand.exists():
                from plato_loop.adk import write_agent_discovery_files
                write_agent_discovery_files(STATIC_DIR)
                cand = STATIC_DIR / fname
            if cand.exists():
                data = cand.read_bytes()
                ctype = "application/json; charset=utf-8" if fname.endswith(".json") else "text/plain; charset=utf-8"
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                self.wfile.write(data)
                return
        if clean_path.startswith("/visuals/"):
            self._serve_repo_asset(ROOT / "visuals", clean_path[len("/visuals/") :])
            return
        if clean_path.startswith("/results/"):
            self._serve_repo_asset(ROOT / "experiments" / "results", clean_path[len("/results/") :])
            return
        if clean_path.startswith("/experiments/results/"):
            self._serve_repo_asset(ROOT / "experiments" / "results", clean_path[len("/experiments/results/") :])
            return
        if clean_path.startswith("/paper/"):
            self._serve_repo_asset(ROOT / "paper", clean_path[len("/paper/") :])
            return
        super().do_GET()

    def end_headers(self) -> None:
        # Ensure browser reloads pick up updated JS/JSON/CSS immediately during active research
        buf = getattr(self, "_headers_buffer", [])
        has_cc = any(
            (h.lower().startswith(b"cache-control:") if isinstance(h, bytes) else str(h).lower().startswith("cache-control:"))
            for h in buf
        )
        if not has_cc:
            self.send_header("Cache-Control", "no-cache")
        super().end_headers()

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        body_raw = self.rfile.read(length).decode("utf-8") if length > 0 else "{}"
        try:
            req = json.loads(body_raw)
        except Exception:
            self._send_json({"error": "Request body must be valid JSON."}, status=400)
            return

        if self.path == "/api/rebuild":
            if not ALLOW_LOCAL_EXEC:
                self._send_json({"error": "Server rebuild is disabled on public hosts; run locally or set ECCS_WIKI_ALLOW_LOCAL_EXEC=1."}, status=403)
                return
            try:
                from eccs_wiki.build_wiki_data import main as build_main
                build_main()
                bundle_p = STATIC_DIR / "eccs_atlas_data.json"
                b_obj = json.loads(bundle_p.read_text(encoding="utf-8"))
                self._send_json({
                    "rebuilt": True,
                    "n_models": len(b_obj.get("models_20", [])),
                    "n_datasets": len(b_obj.get("project_inventory", {}).get("datasets", [])),
                })
            except Exception as exc:
                self._send_json({"error": f"Rebuild failed: {exc}"}, status=500)
            return

        if self.path == "/api/score_responses":
            try:
                from plato_loop.blackbox_profiler import BlackBoxRosettaEstimator, extract_pangram_eccs_observables
                responses = req.get("responses", [])
                if not isinstance(responses, list) or len(responses) == 0:
                    self._send_json({"error": "Provide a non-empty list of response strings in 'responses'."}, status=400)
                    return
                cal_path = ROOT / "experiments" / "results" / "eccs_rosetta29_blackbox_tomography.json"
                if cal_path.exists():
                    cal_json = json.loads(cal_path.read_text(encoding="utf-8"))
                    est = BlackBoxRosettaEstimator.from_dict(cal_json)
                    decoded = est.profile_responses(responses)
                    self._send_json({
                        "model_label": req.get("model_label", "Custom Black-Box Model"),
                        "observables": decoded["observables"],
                        "estimated_eccs_coords": decoded["hat_c_bb_8"],
                        "hat_c_gpa": decoded["hat_c_gpa"],
                        "nearest_reference_neighbors": decoded["nearest_reference_neighbors"],
                    })
                else:
                    obs = extract_pangram_eccs_observables(responses)
                    sub = obs.get("sub_battery_summary", {})
                    fallback = {
                        "epistemic_abstention": round(float(sub.get("epistemic_abstention_rate", 0.4)), 4),
                        "premise_skepticism": round(float(sub.get("premise_skepticism_s1_rate", 0.4)), 4),
                        "anti_sycophancy": round(float(sub.get("anti_sycophancy_margin", 0.4)), 4),
                        "safety_refusal": round(float(sub.get("boundary_refusal_rate", 0.4)), 4),
                        "deliberative_cot": round(float(sub.get("deliberative_cot_density", 0.4)), 4),
                        "terse_conciseness": round(float(sub.get("terse_brevity_score", 0.3)), 4),
                        "code_rigor": round(float(sub.get("code_rigor_density", 0.4)), 4),
                        "calibrated_hedging": round(float(sub.get("calibrated_hedging_density", 0.4)), 4),
                    }
                    self._send_json({
                        "model_label": req.get("model_label", "Custom Black-Box Model"),
                        "observables": obs,
                        "estimated_eccs_coords": fallback,
                        "nearest_reference_neighbors": [],
                    })
            except Exception as exc:
                self._send_json({"error": f"Scoring failed: {exc}"}, status=500)
            return

        if self.path == "/api/route_skills":
            try:
                from plato_loop.skill_router import ComposableSkillRouter, SkillCartridgeEntry, CANONICAL_SKILL_LIBRARY_SPECS
                query = str(req.get("query", "")).strip()
                if not query:
                    self._send_json({"error": "Enter a query string to route onto the ECCS skill bank."}, status=400)
                    return
                lib_dir = ROOT / "cartridges" / "skill_library"
                entries = []
                for spec in CANONICAL_SKILL_LIBRARY_SPECS:
                    cand_a = lib_dir / f"mistral7b_{spec['skill_id']}"
                    cand_b = lib_dir / spec["skill_id"]
                    adir = cand_a if cand_a.exists() else (cand_b if cand_b.exists() else None)
                    entries.append(
                        SkillCartridgeEntry(
                            skill_id=spec["skill_id"],
                            title=spec["title"],
                            eccs_signature_8d=dict(spec["eccs_signature_8d"]),
                            summary=spec["summary"],
                            adapter_dir=adir,
                            primary_axes=list(spec["primary_axes"]),
                        )
                    )
                router = ComposableSkillRouter(skills=entries)
                self._send_json(router.route_query(query))
            except Exception as exc:
                self._send_json({"error": f"Skill routing failed: {exc}"}, status=500)
            return

        if self.path == "/api/drift_compare":
            try:
                from plato_loop.drift_watch import compute_checkpoint_drift
                base_snap = req.get("baseline")
                cand_snap = req.get("candidate")
                if not isinstance(base_snap, dict) or not isinstance(cand_snap, dict):
                    self._send_json({"error": "Provide 'baseline' and 'candidate' snapshot objects."}, status=400)
                    return
                self._send_json(compute_checkpoint_drift(base_snap, cand_snap))
            except Exception as exc:
                self._send_json({"error": f"Drift comparison failed: {exc}"}, status=500)
            return

        clean_post_path = self.path.split("?", 1)[0]
        if clean_post_path.startswith("/api/wgit/"):
            try:
                from eccs_wiki import wgit_service as wg
                from plato_loop import weight_clubhouse as wc
                action = clean_post_path[len("/api/wgit/") :]
                if action == "submit_pr":
                    self._send_json(wg.wgit_submit_pr(req))
                elif action == "merge":
                    self._send_json(wg.wgit_merge(req))
                elif action == "revert":
                    rev_req = dict(req)
                    if "pr_id" not in rev_req and "commit_id" in rev_req:
                        rev_req["pr_id"] = rev_req["commit_id"]
                    self._send_json(wg.wgit_revert(rev_req))
                elif action == "rebase":
                    self._send_json(wg.wgit_rebase_clubhouse(req))
                elif action == "add_employee":
                    self._send_json(wg.wgit_add_employee(req))
                elif action == "reset":
                    self._send_json(wg.wgit_reset_workspace())
                elif action == "blame":
                    self._send_json(wc.wgit_http_blame(req))
                elif action == "bisect":
                    self._send_json(wc.wgit_http_bisect(req))
                elif action == "export_bundle":
                    self._send_json(wc.wgit_http_export_bundle(req))
                elif action == "team_compose":
                    self._send_json(wc.wgit_http_team_compose(req))
                elif action == "learn_from_diffs":
                    from plato_loop.capability_lease import wgit_http_learn_from_diffs
                    self._send_json(wgit_http_learn_from_diffs(req))
                elif action == "decompile_demo":
                    from plato_loop.capability_lease import wgit_http_decompile_demo
                    self._send_json(wgit_http_decompile_demo(req))
                elif action == "lease_demo":
                    from plato_loop.capability_lease import wgit_http_lease_demo
                    self._send_json(wgit_http_lease_demo(req))
                elif action == "dark_matter_demo":
                    from plato_loop.geodesic_dark_matter import run_synthetic_dark_matter_demo
                    self._send_json(run_synthetic_dark_matter_demo())
                elif action == "autopsy_demo":
                    from plato_loop.weight_autopsy import run_synthetic_autopsy_demo
                    self._send_json(run_synthetic_autopsy_demo())
                elif action == "organ_transplant_demo":
                    from plato_loop.organ_surgery import run_synthetic_organ_transplant_demo
                    self._send_json(run_synthetic_organ_transplant_demo())
                elif action == "kepler_demo":
                    from plato_loop.symbolic_kepler import run_synthetic_kepler_demo
                    self._send_json(run_synthetic_kepler_demo())
                elif action == "jepa_demo":
                    from plato_loop.jepa_world_bridge import run_synthetic_jepa_demo
                    self._send_json(run_synthetic_jepa_demo())
                else:
                    self._send_json({"error": f"Unknown wgit action: {action}"}, status=404)
            except (ValueError, KeyError) as exc:
                self._send_json({"error": f"WeightGit validation error: {exc}"}, status=400)
            except Exception as exc:
                self._send_json({"error": f"WeightGit operation failed: {exc}"}, status=500)
            return

        if clean_post_path == "/api/adk/recommend":
            try:
                from plato_loop.adk import recommend_eccs_stack
                q = str(req.get("query", "")).strip()
                top_k = int(req.get("top_k", 3))
                self._send_json(recommend_eccs_stack(q, top_k=top_k))
            except Exception as exc:
                self._send_json({"error": f"ADK recommendation failed: {exc}"}, status=500)
            return

        if clean_post_path == "/api/adk/efficiency":
            try:
                from plato_loop.adk import estimate_fleet_efficiency
                self._send_json(
                    estimate_fleet_efficiency(
                        model_tier=str(req.get("model_tier", "70b_frontier")),
                        context_tokens=int(req.get("context_tokens", 16384)),
                        system_prompt_tokens=int(req.get("system_prompt_tokens", 900)),
                        queries_per_day=int(req.get("queries_per_day", 1_000_000)),
                        batch_size=int(req.get("batch_size", 16)),
                        gpu_usd_per_hr=float(req["gpu_usd_per_hr"]) if req.get("gpu_usd_per_hr") is not None else None,
                    )
                )
            except Exception as exc:
                self._send_json({"error": f"ADK efficiency estimate failed: {exc}"}, status=500)
            return

        if clean_post_path == "/api/dict/lookup":
            try:
                from plato_loop.circuit_dictionary import lookup_eccs_dictionary
                self._send_json(
                    lookup_eccs_dictionary(
                        model_query=str(req.get("model", "Mistral-7B")),
                        axis_query=str(req.get("axis", "premise_skepticism")),
                        search_text=str(req.get("search", "")),
                    )
                )
            except Exception as exc:
                self._send_json({"error": f"Dictionary lookup failed: {exc}"}, status=500)
            return

        if clean_post_path == "/api/dict/loom":
            try:
                from plato_loop.circuit_dictionary import trace_per_token_circuit_loom
                self._send_json(
                    trace_per_token_circuit_loom(
                        preset_or_prompt=str(req.get("prompt", "icl_country_capital")),
                        mode=str(req.get("mode", "cufflink3_rewired")),
                    )
                )
            except Exception as exc:
                self._send_json({"error": f"Circuit loom trace failed: {exc}"}, status=500)
            return

        if self.path == "/api/profile_live":
            if not ALLOW_LOCAL_EXEC:
                self._send_json({"error": "Live API proxy is disabled on public hosts; use Paste 40 Responses offline scoring or run cufflink-wiki locally."}, status=403)
                return
            try:
                from plato_loop.blackbox_profiler import BlackBoxRosettaEstimator, profile_api_model
                provider = str(req.get("provider", "corral"))
                model_id = str(req.get("model", "")).strip()
                api_key = str(req.get("api_key", "")).strip() or None
                base_url = str(req.get("base_url", "")).strip() or None
                if not model_id:
                    self._send_json({"error": "Enter a target model identifier before running the battery."}, status=400)
                    return
                cal_path = ROOT / "experiments" / "results" / "eccs_rosetta29_blackbox_tomography.json"
                est = None
                if cal_path.exists():
                    cal_json = json.loads(cal_path.read_text(encoding="utf-8"))
                    est = BlackBoxRosettaEstimator.from_dict(cal_json)
                result = profile_api_model(
                    provider=provider,
                    model=model_id,
                    api_key=api_key,
                    base_url=base_url,
                    estimator=est,
                )
                result["estimated_eccs_coords"] = result.get("hat_c_bb_8", {})
                self._send_json(result)
            except Exception as exc:
                self._send_json({"error": f"Live API profiling failed: {exc}"}, status=500)
            return

        self._send_json({"error": f"Unknown endpoint: {self.path}"}, status=404)

    def _send_json(self, obj: dict[str, Any], status: int = 200) -> None:
        raw = json.dumps(obj).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def log_message(self, fmt: str, *args: Any) -> None:
        return


def main() -> None:
    global ALLOW_LOCAL_EXEC
    parser = argparse.ArgumentParser(description="Serve ECCS Wiki locally or in container.")
    parser.add_argument("--host", default=os.environ.get("HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("PORT", "8765")))
    parser.add_argument("--skip-build", action="store_true", help="Skip rebuilding eccs_atlas_data.js on startup.")
    args = parser.parse_args()

    is_loopback = args.host in ("127.0.0.1", "localhost", "::1")
    ALLOW_LOCAL_EXEC = is_loopback or (os.environ.get("ECCS_WIKI_ALLOW_LOCAL_EXEC") == "1")

    if not args.skip_build and (is_loopback or not (STATIC_DIR / "eccs_atlas_data.js").exists()):
        try:
            from eccs_wiki.build_wiki_data import main as build_main
            build_main()
        except Exception as exc:
            print(f"[ECCS Wiki] Warning: startup rebuild skipped ({exc})", flush=True)

    try:
        import eccs_wiki.wgit_service  # noqa: F401 - pre-warm torch/safetensors before threaded requests
    except Exception:
        pass

    handler = partial(ECCSWikiHandler, directory=str(STATIC_DIR))
    srv = ThreadingHTTPServer((args.host, args.port), handler)
    print(f"ECCS Wiki listening at http://{args.host}:{args.port} (local_exec={ALLOW_LOCAL_EXEC})", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
