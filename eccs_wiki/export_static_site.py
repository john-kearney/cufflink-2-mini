"""Static-site bundler for deploying ECCS Wiki & WeightGit Observatory to any static CDN.

Produces a 100% self-contained static directory (`dist_site/` by default) ready for:
  - Cloudflare Pages (`npx wrangler pages deploy dist_site`)
  - Vercel (`vercel deploy dist_site --prod`)
  - Netlify (`netlify deploy --dir=dist_site --prod`)
  - GitHub Pages (works at both root `/` and project subpaths like `/cufflink-2-mini/`)

In addition to copying `eccs_wiki/static/`, `visuals/*.png`, `experiments/results/*.json`,
and `paper/cufflink_eccs_preprint.pdf`, this exporter precomputes `static_api_demos.js`
from the live `plato_loop` Python SDK so every interactive studio button (`WeightGit`,
`Clubhouse learn-from-diffs`, `cufflink-unbake`, `cufflink-lock`, and `v4.0` Mech-Interp
studios) runs client-side with zero HTTP 404/500 errors when no Python server is attached.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

STATIC_SRC = Path(__file__).resolve().parent / "static"


def _scrub_local_paths(obj: Any) -> Any:
    """Recursively strip absolute host checkout prefixes (`str(ROOT)/`) from exported JSON payloads."""
    prefix = str(ROOT) + "/"
    if isinstance(obj, str):
        return obj.replace(prefix, "").replace(str(ROOT), ".")
    if isinstance(obj, list):
        return [_scrub_local_paths(x) for x in obj]
    if isinstance(obj, dict):
        return {k: _scrub_local_paths(v) for k, v in obj.items()}
    return obj


def build_static_api_demos() -> dict[str, Any]:
    """Precompute deterministic SDK outputs for serverless static-CDN fallback."""
    demos: dict[str, Any] = {"static_mode_ready": True}

    try:
        from eccs_wiki.wgit_service import wgit_get_state
        demos["wgit_state"] = wgit_get_state()
    except Exception as exc:
        demos["wgit_state_error"] = str(exc)

    try:
        from plato_loop.capability_lease import (
            wgit_http_decompile_demo,
            wgit_http_learn_from_diffs,
            wgit_http_lease_demo,
        )
        demos["unbake_demo_verbose"] = wgit_http_decompile_demo({"unbake_axes": ["Y_verbose"]})
        demos["unbake_demo_both"] = wgit_http_decompile_demo({"unbake_axes": ["Y_verbose", "Y_stance"]})
        demos["lock_demo_r4_armed"] = wgit_http_lease_demo({"rank_r": 4, "arm_razor": True})
        demos["lock_demo_r4_unarmed"] = wgit_http_lease_demo({"rank_r": 4, "arm_razor": False})
        diff_presets_out: dict[str, Any] = {}
        for key in ("staff_rust_minimalist", "principal_sec_auditor", "concise_quant_researcher"):
            try:
                diff_presets_out[key] = wgit_http_learn_from_diffs({"preset": key})
            except Exception:
                pass
        demos["diff_clones"] = diff_presets_out
    except Exception as exc:
        demos["lock_demo_error"] = str(exc)

    # v4.0 demos
    try:
        from plato_loop.geodesic_dark_matter import run_synthetic_dark_matter_demo
        demos["dark_matter_demo"] = run_synthetic_dark_matter_demo()
    except Exception:
        pass

    try:
        from plato_loop.weight_autopsy import run_synthetic_autopsy_demo
        demos["autopsy_demo"] = run_synthetic_autopsy_demo()
    except Exception:
        pass

    try:
        from plato_loop.organ_surgery import run_synthetic_organ_transplant_demo
        demos["organ_transplant_demo"] = run_synthetic_organ_transplant_demo()
    except Exception:
        pass

    try:
        from plato_loop.symbolic_kepler import run_synthetic_kepler_demo
        demos["symbolic_kepler_demo"] = run_synthetic_kepler_demo()
    except Exception:
        pass

    try:
        from plato_loop.pocket_giants import run_synthetic_pocket_giants_demo
        demos["pocket_giants_demo"] = run_synthetic_pocket_giants_demo()
    except Exception:
        pass

    try:
        from plato_loop.jepa_world_bridge import run_synthetic_jepa_demo
        demos["jepa_demo"] = run_synthetic_jepa_demo()
    except Exception:
        pass

    try:
        from plato_loop.coordinate_rl import run_synthetic_coordinate_rl_demo
        demos["coordinate_rl_demo"] = run_synthetic_coordinate_rl_demo()
    except Exception:
        pass

    return _scrub_local_paths(demos)


def _rewrite_subpath_safe_urls(text: str) -> str:
    """Convert root-anchored `/visuals/`, `/results/`, `/paper/` asset URLs to relative `./...`."""
    out = text
    for folder in ("visuals", "results", "paper"):
        out = out.replace(f'"/{folder}/', f'"./{folder}/')
        out = out.replace(f"'/{folder}/", f"'./{folder}/")
        out = out.replace(f"href=\"/{folder}/", f"href=\"./{folder}/")
        out = out.replace(f"src=\"/{folder}/", f"src=\"./{folder}/")
    return out


def export_static_site(out_dir: Path, rebuild_bundle: bool = True) -> dict[str, Any]:
    if rebuild_bundle:
        from eccs_wiki.build_wiki_data import main as rebuild_main
        rebuild_main()

    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Copy static web studio files (excluding deprecated standalone pocket 3D gallery assets)
    shutil.copytree(
        STATIC_SRC,
        out_dir,
        dirs_exist_ok=True,
        ignore=shutil.ignore_patterns("pocket_studio.js", "pocket_giants_data.js", "micro_3d_gallery"),
    )

    # 2. Copy publication visual plates
    vis_dst = out_dir / "visuals"
    vis_dst.mkdir(parents=True, exist_ok=True)
    n_figs = 0
    for png in sorted((ROOT / "visuals").glob("*.png")):
        shutil.copy2(png, vis_dst / png.name)
        n_figs += 1

    # 3. Copy audited empirical JSON datasets
    res_dst = out_dir / "results"
    res_dst.mkdir(parents=True, exist_ok=True)
    n_json = 0
    for jf in sorted((ROOT / "experiments" / "results").glob("*.json")):
        shutil.copy2(jf, res_dst / jf.name)
        n_json += 1

    # 4. Copy compiled preprint PDF and Markdown manuscript
    pap_dst = out_dir / "paper"
    pap_dst.mkdir(parents=True, exist_ok=True)
    for pf in ("cufflink_eccs_preprint.pdf", "CUFFLINK_UNIVERSAL_XY_PREPRINT.md"):
        src_p = ROOT / "paper" / pf
        if src_p.exists():
            shutil.copy2(src_p, pap_dst / pf)

    # 4b. Copy open-weight Pocket Giant, Coordinate-RL Organ & Skill cartridges (<24 MiB CDN-safe)
    cart_src = ROOT / "cartridges"
    if cart_src.exists():
        cart_dst = out_dir / "cartridges"
        for sub_c in sorted(cart_src.iterdir()):
            if sub_c.is_file() and sub_c.suffix == ".eccs_organ" and sub_c.stat().st_size < 24 * 1024 * 1024:
                cart_dst.mkdir(parents=True, exist_ok=True)
                shutil.copy2(sub_c, cart_dst / sub_c.name)
            elif sub_c.is_dir() and any(tag in sub_c.name for tag in ("micro_swe", "zcad_edits0", "cufflink_agent")):
                for f_in in sub_c.iterdir():
                    if f_in.is_file() and f_in.stat().st_size < 24 * 1024 * 1024:
                        target_f = cart_dst / sub_c.name / f_in.name
                        target_f.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(f_in, target_f)

    # 5. Precompute static API fallback demos
    demos = build_static_api_demos()
    demos_js = "window.ECCS_STATIC_API_DEMOS = " + json.dumps(demos, indent=2) + ";\n"
    (out_dir / "static_api_demos.js").write_text(demos_js, encoding="utf-8")

    # 6. Rewrite root-anchored asset URLs in exported text files so subpath hosting works cleanly
    for fname in ("index.html", "app.js", "eccs_atlas_data.js", "eccs_atlas_data.json"):
        fp = out_dir / fname
        if fp.exists():
            raw = fp.read_text(encoding="utf-8")
            patched = _rewrite_subpath_safe_urls(raw)
            if fname == "index.html" and "static_api_demos.js" not in patched:
                patched = patched.replace(
                    '<script src="eccs_atlas_data.js"></script>',
                    '<script src="eccs_atlas_data.js"></script>\n  <script src="static_api_demos.js"></script>',
                )
            fp.write_text(patched, encoding="utf-8")

    # 7. Add `.nojekyll`, `_headers`, and v5.0 Agent Discovery files (`llms.txt`, `llms-full.txt`, `SKILL.md`, `agent_manifest.json`)
    try:
        from plato_loop.adk import write_agent_discovery_files
        write_agent_discovery_files(out_dir)
    except Exception:
        pass
    (out_dir / ".nojekyll").write_text("", encoding="utf-8")
    (out_dir / "_redirects").write_text(
        "/experiments/results/:file /results/:file 200\n",
        encoding="utf-8",
    )
    (out_dir / "_headers").write_text(
        "/*\n"
        "  X-Content-Type-Options: nosniff\n"
        "  Referrer-Policy: strict-origin-when-cross-origin\n"
        "/verify_eccs.py\n"
        "  Content-Type: text/x-python; charset=utf-8\n"
        "  Access-Control-Allow-Origin: *\n"
        "/*.json\n"
        "  Access-Control-Allow-Origin: *\n"
        "/results/*.json\n"
        "  Access-Control-Allow-Origin: *\n"
        "/llms.txt\n"
        "  Access-Control-Allow-Origin: *\n"
        "/llms-full.txt\n"
        "  Access-Control-Allow-Origin: *\n"
        "/SKILL.md\n"
        "  Access-Control-Allow-Origin: *\n",
        encoding="utf-8",
    )

    total_bytes = sum(p.stat().st_size for p in out_dir.rglob("*") if p.is_file())
    summary = {
        "out_dir": str(out_dir),
        "figures_copied": n_figs,
        "datasets_copied": n_json,
        "pdf_included": (pap_dst / "cufflink_eccs_preprint.pdf").exists(),
        "total_size_mib": round(total_bytes / (1024 * 1024), 2),
    }
    print(f"[ECCS Static Export] Ready at {out_dir.name}/: {summary}")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Export self-contained static ECCS Observatory site.")
    ap.add_argument("--out", type=str, default="dist_site", help="Output directory for static site bundle.")
    ap.add_argument("--no-rebuild", action="store_true", help="Skip running build_wiki_data first.")
    args = ap.parse_args()
    export_static_site(Path(args.out), rebuild_bundle=not args.no_rebuild)


if __name__ == "__main__":
    main()
