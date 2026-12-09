#!/usr/bin/env python3
"""Render the 1200x630 OpenGraph / X (Twitter) summary_large_image social card for eccs-research.com.

Uses Playwright headless Chromium at 2x deviceScaleFactor (2400x1260) and Lanczos-downsamples
to an ultra-crisp 1200x630 PNG so CSS flexbox/grid layout guarantees zero text clipping or
badge overflow across all social preview crawlers.
"""

from __future__ import annotations

from pathlib import Path
import re
from PIL import Image
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
BRAND_DIR = ROOT / "eccs_wiki" / "static" / "brand"
ICON_DARK_SVG = BRAND_DIR / "icon-dark.svg"
OUT_PRIMARY = BRAND_DIR / "og-social-card.png"
OUT_VERSIONED = BRAND_DIR / "og-social-card-v62.png"


def _load_transparent_key_svg() -> str:
    raw = ICON_DARK_SVG.read_text(encoding="utf-8")
    # Remove opaque black background rect so white halftone relief dots sit cleanly on card surface
    raw = re.sub(r'<rect[^>]*fill="#000000"[^>]*/>', "", raw, count=1)
    raw = re.sub(r'width="128"\s+height="128"', 'width="184" height="184"', raw, count=1)
    return raw


def build_html(key_svg: str) -> str:
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<link rel="preconnect" href="https://fonts.googleapis.com" />
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin />
<link href="https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@500;600&family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap" rel="stylesheet" />
<style>
  * {{
    box-sizing: border-box;
    margin: 0;
    padding: 0;
  }}
  html, body {{
    width: 1200px;
    height: 630px;
    overflow: hidden;
    background: #090E1A;
    color: #F8FAFC;
    font-family: "Plus Jakarta Sans", -apple-system, BlinkMacSystemFont, sans-serif;
    -webkit-font-smoothing: antialiased;
  }}
  .canvas {{
    position: relative;
    width: 1200px;
    height: 630px;
    padding: 48px 64px 58px 64px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    background:
      radial-gradient(520px 340px at 84% 38%, rgba(37, 99, 235, 0.18), transparent 72%),
      radial-gradient(460px 280px at 16% 18%, rgba(14, 165, 233, 0.08), transparent 70%),
      linear-gradient(180deg, #0A101D 0%, #080C16 100%);
  }}
  .grid-overlay {{
    position: absolute;
    inset: 0;
    background-image:
      linear-gradient(to right, rgba(148, 163, 184, 0.055) 1px, transparent 1px),
      linear-gradient(to bottom, rgba(148, 163, 184, 0.055) 1px, transparent 1px);
    background-size: 60px 60px;
    pointer-events: none;
  }}
  .topbar {{
    position: relative;
    z-index: 2;
    display: flex;
    align-items: center;
    justify-content: space-between;
  }}
  .eyebrow-pill {{
    display: inline-flex;
    align-items: center;
    gap: 10px;
    padding: 9px 18px;
    border-radius: 8px;
    background: rgba(29, 78, 216, 0.24);
    border: 1px solid rgba(96, 165, 250, 0.38);
    font-family: "JetBrains Mono", monospace;
    font-size: 13.5px;
    font-weight: 600;
    letter-spacing: 0.06em;
    color: #93C5FD;
    white-space: nowrap;
  }}
  .pill-dot {{
    width: 7px;
    height: 7px;
    border-radius: 999px;
    background: #60A5FA;
    box-shadow: 0 0 10px rgba(96, 165, 250, 0.85);
  }}
  .domain-tag {{
    font-family: "JetBrains Mono", monospace;
    font-size: 15px;
    font-weight: 500;
    color: #94A3B8;
    letter-spacing: 0.02em;
  }}
  .hero {{
    position: relative;
    z-index: 2;
    display: grid;
    grid-template-columns: 1fr 208px;
    align-items: center;
    gap: 36px;
    margin: 6px 0 10px 0;
  }}
  .hero-title {{
    font-size: 50px;
    font-weight: 800;
    line-height: 1.1;
    letter-spacing: -0.028em;
    color: #F8FAFC;
    margin-bottom: 16px;
  }}
  .hero-title span {{
    color: #93C5FD;
    font-weight: 700;
  }}
  .hero-sub {{
    font-size: 20.5px;
    font-weight: 400;
    line-height: 1.44;
    color: #CBD5E1;
    max-width: 790px;
  }}
  .key-emblem {{
    width: 196px;
    height: 196px;
    border-radius: 22px;
    background: rgba(15, 23, 42, 0.78);
    border: 1px solid rgba(148, 163, 184, 0.18);
    box-shadow: 0 16px 40px rgba(0, 0, 0, 0.42);
    display: flex;
    align-items: center;
    justify-content: center;
  }}
  .metrics-grid {{
    position: relative;
    z-index: 2;
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 20px;
  }}
  .metric-card {{
    background: rgba(15, 23, 42, 0.82);
    border: 1px solid rgba(148, 163, 184, 0.2);
    border-radius: 14px;
    padding: 18px 22px;
    display: flex;
    flex-direction: column;
    gap: 7px;
  }}
  .metric-kicker {{
    display: flex;
    align-items: baseline;
    gap: 9px;
  }}
  .metric-val {{
    font-family: "JetBrains Mono", monospace;
    font-size: 22px;
    font-weight: 600;
    letter-spacing: -0.02em;
  }}
  .val-blue {{ color: #60A5FA; }}
  .val-emerald {{ color: #34D399; }}
  .val-amber {{ color: #FBBF24; }}
  .metric-label {{
    font-size: 14.5px;
    font-weight: 700;
    color: #F1F5F9;
    letter-spacing: -0.01em;
  }}
  .metric-desc {{
    font-size: 13.5px;
    line-height: 1.42;
    color: #94A3B8;
  }}
</style>
</head>
<body>
  <div class="canvas">
    <div class="grid-overlay"></div>

    <div class="topbar">
      <div class="eyebrow-pill">
        <span class="pill-dot"></span>
        <span>ECCS &middot; 55 MODELS &middot; 62 EXPERIMENTS</span>
      </div>
      <div class="domain-tag">eccs-research.com</div>
    </div>

    <div class="hero">
      <div>
        <h1 class="hero-title">Executive Control<br />Coordinate System <span>(ECCS)</span></h1>
        <p class="hero-sub">A universal subspace for routing, verification, and reasoning control across neural models, separated from where models store facts.</p>
      </div>
      <div class="key-emblem">
        {key_svg}
      </div>
    </div>

    <div class="metrics-grid">
      <div class="metric-card">
        <div class="metric-kicker">
          <span class="metric-val val-blue">~97%</span>
          <span class="metric-label">Orthogonal Split</span>
        </div>
        <p class="metric-desc">Separates curved factual memory from flat, shared executive control</p>
      </div>

      <div class="metric-card">
        <div class="metric-kicker">
          <span class="metric-val val-emerald">0-Grad</span>
          <span class="metric-label">Cross-Family RL</span>
        </div>
        <p class="metric-desc">Zero-shot capability transfer across model families without breaking facts</p>
      </div>

      <div class="metric-card">
        <div class="metric-kicker">
          <span class="metric-val val-amber">95%</span>
          <span class="metric-label">&lt;think&gt; Loop Catch</span>
        </div>
        <p class="metric-desc">Unverbalized signal flags doomed reasoning traces where logits go blind</p>
      </div>
    </div>
  </div>
</body>
</html>
"""


def main() -> None:
    html = build_html(_load_transparent_key_svg())
    tmp_2x = BRAND_DIR / "_og_tmp_2x.png"
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="chrome")
        page = browser.new_page(viewport={"width": 1200, "height": 630}, device_scale_factor=2)
        page.set_content(html, wait_until="networkidle")
        page.wait_for_timeout(400)
        page.screenshot(path=str(tmp_2x), type="png")
        browser.close()

    img = Image.open(tmp_2x)
    img_1x = img.resize((1200, 630), Image.Resampling.LANCZOS)
    img_1x.save(OUT_PRIMARY, format="PNG", optimize=True)
    img_1x.save(OUT_VERSIONED, format="PNG", optimize=True)
    tmp_2x.unlink(missing_ok=True)
    print(f"Saved {OUT_PRIMARY} ({OUT_PRIMARY.stat().st_size} bytes)")
    print(f"Saved {OUT_VERSIONED} ({OUT_VERSIONED.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
