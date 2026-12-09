#!/usr/bin/env python3
"""Render the 1200x630 OpenGraph / X (Twitter) summary_large_image social card for eccs-research.com.

Uses Playwright headless Chrome at 2x deviceScaleFactor (2400x1260) and Lanczos-downsamples
to an ultra-crisp 1200x630 PNG optimized for legibility when scaled down inside X timeline cards.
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
OUT_V62 = BRAND_DIR / "og-social-card-v62.png"
OUT_V63 = BRAND_DIR / "og-social-card-v63.png"


def _load_transparent_key_svg() -> str:
    raw = ICON_DARK_SVG.read_text(encoding="utf-8")
    raw = re.sub(r'<rect[^>]*fill="#000000"[^>]*/>', "", raw, count=1)
    raw = re.sub(r'width="128"\s+height="128"', 'width="176" height="176"', raw, count=1)
    return raw


def build_html(key_svg: str) -> str:
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<link rel="preconnect" href="https://fonts.googleapis.com" />
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin />
<link href="https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@600;700&family=Plus+Jakarta+Sans:wght@500;600;700;800&display=swap" rel="stylesheet" />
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
    padding: 42px 60px 54px 60px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    background:
      radial-gradient(520px 340px at 84% 34%, rgba(37, 99, 235, 0.20), transparent 72%),
      radial-gradient(460px 280px at 16% 18%, rgba(14, 165, 233, 0.09), transparent 70%),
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
    background: rgba(29, 78, 216, 0.28);
    border: 1.5px solid rgba(96, 165, 250, 0.48);
    font-family: "JetBrains Mono", monospace;
    font-size: 14px;
    font-weight: 700;
    letter-spacing: 0.05em;
    color: #BFDBFE;
    white-space: nowrap;
  }}
  .pill-dot {{
    width: 8px;
    height: 8px;
    border-radius: 999px;
    background: #60A5FA;
    box-shadow: 0 0 10px rgba(96, 165, 250, 0.9);
  }}
  .domain-tag {{
    font-family: "JetBrains Mono", monospace;
    font-size: 16px;
    font-weight: 600;
    color: #CBD5E1;
    letter-spacing: 0.02em;
  }}
  .hero {{
    position: relative;
    z-index: 2;
    display: grid;
    grid-template-columns: 1fr 196px;
    align-items: center;
    gap: 32px;
    margin: 2px 0 6px 0;
  }}
  .hero-title {{
    font-size: 50px;
    font-weight: 800;
    line-height: 1.08;
    letter-spacing: -0.028em;
    color: #FFFFFF;
    margin-bottom: 14px;
  }}
  .hero-title span {{
    color: #93C5FD;
    font-weight: 800;
  }}
  .hero-sub {{
    font-size: 21px;
    font-weight: 500;
    line-height: 1.4;
    color: #E2E8F0;
    max-width: 810px;
  }}
  .key-emblem {{
    width: 188px;
    height: 188px;
    border-radius: 22px;
    background: rgba(15, 23, 42, 0.85);
    border: 1.5px solid rgba(148, 163, 184, 0.26);
    box-shadow: 0 16px 40px rgba(0, 0, 0, 0.45);
    display: flex;
    align-items: center;
    justify-content: center;
  }}
  .metrics-grid {{
    position: relative;
    z-index: 2;
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 18px;
  }}
  .metric-card {{
    background: linear-gradient(180deg, rgba(22, 34, 59, 0.98) 0%, rgba(14, 22, 40, 0.98) 100%);
    border: 1.5px solid rgba(148, 163, 184, 0.42);
    border-radius: 16px;
    padding: 20px 22px 22px 22px;
    display: flex;
    flex-direction: column;
    gap: 10px;
    box-shadow: 0 10px 24px rgba(0, 0, 0, 0.36);
  }}
  .card-blue {{ border-top: 3.5px solid #60A5FA; }}
  .card-emerald {{ border-top: 3.5px solid #34D399; }}
  .card-amber {{ border-top: 3.5px solid #FBBF24; }}
  .metric-kicker {{
    display: flex;
    align-items: baseline;
    gap: 10px;
  }}
  .metric-val {{
    font-family: "JetBrains Mono", monospace;
    font-size: 34px;
    font-weight: 700;
    letter-spacing: -0.035em;
    line-height: 1;
  }}
  .val-blue {{ color: #60A5FA; }}
  .val-emerald {{ color: #34D399; }}
  .val-amber {{ color: #FBBF24; }}
  .metric-label {{
    font-size: 21px;
    font-weight: 800;
    color: #FFFFFF;
    letter-spacing: -0.018em;
    line-height: 1.08;
  }}
  .metric-desc {{
    font-size: 18.5px;
    font-weight: 700;
    line-height: 1.3;
    color: #F1F5F9;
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
      <div class="metric-card card-blue">
        <div class="metric-kicker">
          <span class="metric-val val-blue">~97%</span>
          <span class="metric-label">Orthogonal</span>
        </div>
        <p class="metric-desc">Separates fact memory from shared control</p>
      </div>

      <div class="metric-card card-emerald">
        <div class="metric-kicker">
          <span class="metric-val val-emerald">0-Grad</span>
          <span class="metric-label">RL Transfer</span>
        </div>
        <p class="metric-desc">Cross-family edits with zero broken facts</p>
      </div>

      <div class="metric-card card-amber">
        <div class="metric-kicker">
          <span class="metric-val val-amber">95%</span>
          <span class="metric-label">Loop Catch</span>
        </div>
        <p class="metric-desc">Flags doomed &lt;think&gt; loops where logits fail</p>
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
    for out_path in (OUT_PRIMARY, OUT_V62, OUT_V63):
        img_1x.save(out_path, format="PNG", optimize=True)
        print(f"Saved {out_path} ({out_path.stat().st_size} bytes)")
    tmp_2x.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
