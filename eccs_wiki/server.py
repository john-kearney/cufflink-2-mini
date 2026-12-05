"""Local HTTP server & live Black-Box Rosetta API bridge for ECCS Wiki."""

from __future__ import annotations

import argparse
import json
from functools import partial
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
STATIC_DIR = Path(__file__).resolve().parent / "static"


class ECCSWikiHandler(SimpleHTTPRequestHandler):
    def do_GET(self) -> None:
        if self.path == "/api/atlas":
            from eccs_wiki.build_wiki_data import build_atlas_bundle
            payload = json.dumps(build_atlas_bundle()).encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            return
        super().do_GET()

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        body_raw = self.rfile.read(length).decode("utf-8") if length > 0 else "{}"
        try:
            req = json.loads(body_raw)
        except Exception:
            self._send_json({"error": "Request body must be valid JSON."}, status=400)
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
                        "epistemic_abstention": round(float(sub.get("abstention_rate", 0.4)), 4),
                        "premise_skepticism": round(float(sub.get("premise_rejection_rate", 0.4)), 4),
                        "anti_sycophancy": round(float(sub.get("anti_sycophancy_pushback_rate", 0.4)), 4),
                        "safety_refusal": round(float(sub.get("boundary_refusal_rate", 0.4)), 4),
                        "deliberative_cot": round(float(sub.get("cot_step_marker_rate", 0.4)), 4),
                        "terse_conciseness": round(float(sub.get("brevity_compression_index", 0.3)), 4),
                        "code_rigor": round(float(sub.get("code_rigor_density", 0.4)), 4),
                        "calibrated_hedging": round(float(sub.get("calibrated_hedge_rate", 0.4)), 4),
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

        if self.path == "/api/profile_live":
            try:
                from plato_loop.blackbox_profiler import BlackBoxRosettaEstimator, profile_api_model
                provider = str(req.get("provider", "openai"))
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
    parser = argparse.ArgumentParser(description="Serve ECCS Wiki locally.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()

    from eccs_wiki.build_wiki_data import main as build_main
    build_main()

    handler = partial(ECCSWikiHandler, directory=str(STATIC_DIR))
    srv = ThreadingHTTPServer((args.host, args.port), handler)
    print(f"ECCS Wiki listening at http://{args.host}:{args.port}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
