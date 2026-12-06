"""Render deterministic 30fps looping scientific explainer video for ECCS (`eccs_manifold_unbending.mp4`).

Visually answers 'How do 4,096 tangled weight dimensions collapse into a simple universal coordinate chart?'
in 4 continuous mathematical acts (450 frames @ 30fps = 15.0s seamless loop):
  Act I   (0.0s - 3.6s): Tangled Nonlinear Layer-0..25% Space X (Curved manifold, Delta_kappa != 0, cos_Y = 0.021)
  Act II  (3.6s - 7.6s): Depth 25% -> 75% Manifold Unbending into Flat Operational Hyperplanes Z (+) Y (Delta_kappa -> 0, 89.4 deg split)
  Act III (7.6s - 11.6s): Closed-Form O(d) Procrustes Gauge Rotation Snapping Rival Architectures 1-to-1 (99.89% Loop Holonomy)
  Act IV  (11.6s - 15.0s): Physical Circuit Binding (0.22% SwiGLU W_down + 0.78% W_OV Heads -> 148 KB .safetensors in 42 ms) & Seamless Reset
"""

from __future__ import annotations

import math
from pathlib import Path
import shutil
import subprocess
import tempfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT_MP4 = ROOT / "eccs_wiki" / "static" / "brand" / "eccs_manifold_unbending.mp4"


def smoothstep(edge0: float, edge1: float, x: float) -> float:
    if x <= edge0:
        return 0.0
    if x >= edge1:
        return 1.0
    t = (x - edge0) / (edge1 - edge0)
    return t * t * (3.0 - 2.0 * t)


def warp_grid(gx: np.ndarray, gy: np.ndarray, bend: float, swirl_sign: float) -> tuple[np.ndarray, np.ndarray]:
    """Smooth nonlinear spiral/saddle manifold warp (`bend=1` tangled Layer-0..25%, `bend=0` flat Euclidean)."""
    r2 = gx * gx + gy * gy
    ang = swirl_sign * bend * 0.62 * np.exp(-0.18 * r2) * (1.0 + 0.28 * r2)
    ca = np.cos(ang)
    sa = np.sin(ang)
    wx = ca * gx - sa * gy + bend * 0.24 * np.sin(1.35 * gy) * swirl_sign
    wy = sa * gx + ca * gy + bend * 0.22 * np.cos(1.25 * gx)
    return wx, wy


def rotate_2d(x: np.ndarray, y: np.ndarray, theta: float) -> tuple[np.ndarray, np.ndarray]:
    c, s = math.cos(theta), math.sin(theta)
    return c * x - s * y, s * x + c * y


def build_base_points() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(20261206)
    # 28 canonical checkpoints across 4 quadrants in flattened operational space
    pts_x = []
    pts_y = []
    quads = []
    specs = [
        (-1.05, 0.95, 0), (-0.55, 1.32, 0), (-1.42, 0.48, 0), (-0.42, 0.35, 0), (-0.95, 0.22, 0), (-1.35, 1.18, 0), (-0.28, 0.88, 0),
        (0.32, 1.25, 1), (0.88, 1.08, 1), (1.38, 0.78, 1), (0.52, 0.42, 1), (1.12, 0.32, 1), (1.48, 1.28, 1), (0.18, 0.74, 1),
        (-1.25, -0.52, 2), (-0.68, -1.18, 2), (-0.32, -0.45, 2), (-1.42, -1.15, 2), (-0.88, -0.75, 2), (-0.22, -1.35, 2), (-1.05, -0.22, 2),
        (0.42, -0.48, 3), (0.95, -0.62, 3), (1.35, -1.18, 3), (0.38, -1.32, 3), (1.18, -0.28, 3), (0.76, -1.05, 3), (1.45, -0.72, 3),
    ]
    for sx, sy, q in specs:
        pts_x.append(sx + rng.normal(0, 0.02))
        pts_y.append(sy + rng.normal(0, 0.02))
        quads.append(q)
    return np.array(pts_x), np.array(pts_y), np.array(quads)


def render_all_frames(tmp_dir: Path, n_frames: int = 450, fps: int = 30) -> list[Path]:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.edgecolor": "#334155",
    })

    pts_x, pts_y, quads = build_base_points()
    # Slight realistic residual noise between Model A and Model B (95.3% canonical cosine!)
    rng_noise = np.random.default_rng(77)
    pts_bx0 = pts_x + rng_noise.normal(0, 0.065, size=pts_x.shape)
    pts_by0 = pts_y + rng_noise.normal(0, 0.065, size=pts_y.shape)

    theta_init = 2.18  # ~125 deg arbitrary orthogonal basis offset before Procrustes O(d)
    grid_vals = np.linspace(-1.75, 1.75, 9)
    fine = np.linspace(-1.75, 1.75, 70)

    q_colors = ["#38BDF8", "#34D399", "#FB7185", "#FBBF24"]

    saved_keyframes: list[Path] = []

    for f_idx in range(n_frames):
        t = f_idx / float(fps)  # 0.0 .. 15.0s

        # Phase weights with seamless return in final 1.1s (13.9s -> 15.0s)
        unbend = smoothstep(3.2, 6.8, t)
        rot_lock = smoothstep(7.2, 10.6, t)
        overlay_merge = smoothstep(8.2, 11.0, t)
        circuit_glow = smoothstep(11.2, 12.4, t) * (1.0 - smoothstep(13.8, 14.8, t))
        reset_fade = smoothstep(13.9, 14.95, t)

        # Apply smooth loop reset back to Act I state at t -> 15.0s
        eff_bend = (1.0 - unbend) * (1.0 - reset_fade) + 1.0 * reset_fade
        eff_theta = theta_init * (1.0 - rot_lock) * (1.0 - reset_fade) + theta_init * reset_fade
        eff_merge = overlay_merge * (1.0 - reset_fade)

        # Dynamic live telemetry readouts
        depth_pct = int(round(12 + 63 * (1.0 - eff_bend)))
        curv_kappa = 42.8 * eff_bend + 0.04 * (1.0 - eff_bend)
        holonomy_fid = 0.094 * eff_bend + (1.0 - eff_bend) * (0.21 + 0.7889 * (rot_lock * (1.0 - reset_fade)))
        cross_cos = 0.021 * eff_bend + (1.0 - eff_bend) * (0.04 + 0.913 * (rot_lock * (1.0 - reset_fade)))

        if t < 3.4 or reset_fade > 0.65:
            act_tag = "ACT I · LAYER 0..25% WORLD SPACE (X)"
            act_title = "Inside raw weights, each LLM warps millions of facts with different curvature (Delta kappa != 0)"
            act_sub = "Single-rotation semantic bridges ('Plato's Key' on X) stall on control (cos = 0.021) because X is high-rank and curved."
            accent = "#FB7185"
        elif t < 7.3:
            act_tag = "ACT II · DEPTH 25% -> 75% MANIFOLD UNBENDING (TM = X + Z + Y)"
            act_title = "Before the linear output head, every LLM must flatten control decisions into straight hyperplanes"
            act_sub = "Peeling off X at 89.4 deg exposes a flat, low-rank operational bundle Z_6 (+) Y_12 (curvature Delta kappa -> 0), still rotated!"
            accent = "#38BDF8"
        elif t < 11.3:
            act_tag = "ACT III · CLOSED-FORM O(d) PROCRUSTES LOCK (99.89% LOOP HOLONOMY)"
            act_title = "Because both control manifolds are flat (Delta kappa = 0), ONE rigid rotation R in O(d) locks them 1-to-1"
            act_sub = "All 12 universal control eigenmodes (p = 0.002) and 6 verification operators snap onto one shared coordinate chart."
            accent = "#34D399"
        else:
            act_tag = "ACT IV · PHYSICAL SILICON BINDING & 42 ms LoRA"
            act_title = "Each coordinate maps directly onto 0.22% of SwiGLU W_down neurons & 0.78% of W_OV attention heads"
            act_sub = "Not a vibe rubric: dialing a coordinate compiles a 148 KB rank-1 LoRA in 42 ms (0 prompt tokens, 0 gradients)."
            accent = "#FBBF24"

        fig = plt.figure(figsize=(12.8, 5.6), dpi=100, facecolor="#0B101B")

        # Header banner
        fig.text(0.038, 0.932, act_tag, fontsize=9.2, fontweight="bold", color=accent, family="monospace")
        fig.text(0.038, 0.878, act_title, fontsize=13.2, fontweight="bold", color="#F8FAFC")
        fig.text(0.038, 0.832, act_sub, fontsize=9.3, color="#94A3B8")

        # Live telemetry pills top-right
        pill_txt = (
            f"Depth: {depth_pct:2d}%   |   Curvature |dk|: {curv_kappa:4.1f}   |   "
            f"3-Cycle Holonomy: {holonomy_fid*100:5.2f}%   |   Cross-Family Cos: {cross_cos:+.3f}"
        )
        fig.text(
            0.965,
            0.930,
            pill_txt,
            ha="right",
            va="center",
            fontsize=8.3,
            family="monospace",
            color="#E2E8F0",
            bbox={"boxstyle": "round,pad=0.32", "facecolor": "#131C2E", "edgecolor": "#334155", "linewidth": 0.9},
        )

        # Left & Center-Left Manifold Panels (sliding together during Act III merge!)
        shift = 0.145 * eff_merge
        ax_a = fig.add_axes([0.04 + shift, 0.13, 0.285, 0.64], facecolor="#0F172A")
        ax_b = fig.add_axes([0.355 - shift, 0.13, 0.285, 0.64], facecolor="#0F172A" if eff_merge < 0.05 else "none")

        for ax in (ax_a, ax_b):
            ax.set_xlim(-2.15, 2.15)
            ax.set_ylim(-2.15, 2.15)
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_color("#1E293B" if eff_merge < 0.8 else "#34D399")
                sp.set_linewidth(1.1)

        if eff_merge > 0.05:
            for sp in ax_b.spines.values():
                sp.set_visible(False)
            ax_b.patch.set_alpha(0.0)

        # Draw Model A Grid (`Llama-3.1-8B`, d=4096)
        grid_alpha_a = 0.34 if eff_merge < 0.6 else 0.42
        for gv in grid_vals:
            gx, gy = warp_grid(fine, np.full_like(fine, gv), eff_bend, 1.0)
            lw = 1.45 if abs(gv) < 1e-6 else 0.65
            col = "#64748B" if abs(gv) < 1e-6 else "#1E293B"
            ax_a.plot(gx, gy, color=col, lw=lw, alpha=grid_alpha_a + (0.35 if abs(gv) < 1e-6 else 0.0))

            gx2, gy2 = warp_grid(np.full_like(fine, gv), fine, eff_bend, 1.0)
            ax_a.plot(gx2, gy2, color=col, lw=lw, alpha=grid_alpha_a + (0.35 if abs(gv) < 1e-6 else 0.0))

        ax_pts_x, ax_pts_y = warp_grid(pts_x, pts_y, eff_bend, 1.0)
        for q_id in range(4):
            mask = quads == q_id
            ax_a.scatter(
                ax_pts_x[mask],
                ax_pts_y[mask],
                s=34,
                c=q_colors[q_id],
                edgecolors="#0F172A",
                linewidths=0.7,
                zorder=5,
                alpha=0.92,
            )

        # Draw Model B Grid (`Qwen2.5-7B`, d=3584 -> rotated by eff_theta & distinct warp swirl_sign=-1.25)
        for gv in grid_vals:
            bx0, by0 = warp_grid(fine, np.full_like(fine, gv), eff_bend, -1.25)
            bx, by = rotate_2d(bx0, by0, eff_theta)
            lw = 1.35 if abs(gv) < 1e-6 else 0.65
            col = "#F59E0B" if abs(gv) < 1e-6 else "#334155"
            ax_b.plot(bx, by, color=col, lw=lw, linestyle="--" if eff_merge > 0.3 else "-", alpha=0.52)

            bx0v, by0v = warp_grid(np.full_like(fine, gv), fine, eff_bend, -1.25)
            bxv, byv = rotate_2d(bx0v, by0v, eff_theta)
            ax_b.plot(bxv, byv, color=col, lw=lw, linestyle="--" if eff_merge > 0.3 else "-", alpha=0.52)

        bx_p0, by_p0 = warp_grid(pts_bx0, pts_by0, eff_bend, -1.25)
        bx_p, by_p = rotate_2d(bx_p0, by_p0, eff_theta)
        for q_id in range(4):
            mask = quads == q_id
            ax_b.scatter(
                bx_p[mask],
                by_p[mask],
                s=36,
                marker="D",
                facecolors="none" if eff_merge > 0.5 else q_colors[q_id],
                edgecolors="#F8FAFC" if eff_merge > 0.5 else "#0F172A",
                linewidths=1.15 if eff_merge > 0.5 else 0.7,
                zorder=6,
                alpha=0.92,
            )

        if eff_merge < 0.45:
            ax_a.set_title("Architecture A: Llama-8B (d = 4,096)", fontsize=9.2, fontweight="bold", color="#E2E8F0", pad=6)
            ax_b.set_title(f"Architecture B: Qwen-7B (d = 3,584, rot={int(math.degrees(eff_theta))} deg)", fontsize=9.2, fontweight="bold", color="#FBBF24", pad=6)
        else:
            ax_a.set_title("Unified Universal Coordinate Chart: 6 Open Families + 27 Closed APIs Locked (R in O(d))", fontsize=9.4, fontweight="bold", color="#34D399", pad=6)

        # Right-Hand Panel: 12-Eigenmode GPA Spectrum + Physical Circuit Matrix
        ax_r1 = fig.add_axes([0.68, 0.47, 0.285, 0.30], facecolor="#0F172A")
        ax_r2 = fig.add_axes([0.68, 0.13, 0.285, 0.26], facecolor="#0F172A")
        for ax in (ax_r1, ax_r2):
            for sp in ax.spines.values():
                sp.set_color("#1E293B")
            ax.tick_params(colors="#94A3B8", labelsize=7.0)

        # Panel R1: 12 GPA Eigenmodes emerging above 500-shuffle null as space flattens & locks
        pcs = np.arange(1, 13)
        true_snr = np.array([4.82, 4.41, 3.89, 3.52, 3.18, 2.94, 2.66, 2.41, 2.19, 1.98, 1.79, 1.62])
        null_ceil = np.ones_like(true_snr) * 1.0
        grow = 0.22 + 0.78 * (1.0 - eff_bend) * (0.35 + 0.65 * (rot_lock * (1.0 - reset_fade)))
        cur_bars = true_snr * grow
        bar_cols = ["#34D399" if i < 2 else "#38BDF8" for i in range(12)]
        ax_r1.bar(pcs, cur_bars, width=0.62, color=bar_cols, edgecolor="#0F172A", linewidth=0.5)
        ax_r1.axhline(1.0, color="#FB7185", linestyle="--", lw=1.1, label="500-Shuffle Null Ceiling (p=0.01)")
        ax_r1.set_xlim(0.3, 12.7)
        ax_r1.set_ylim(0, 5.4)
        ax_r1.set_xticks(pcs)
        ax_r1.set_xticklabels([f"PC{i}" for i in pcs], fontsize=6.4)
        ax_r1.set_ylabel("SNR vs Null", fontsize=7.5, color="#CBD5E1")
        ax_r1.set_title("12/12 GPA Control Eigenmodes (Green = 2D Atlas Slice)", fontsize=8.3, fontweight="bold", color="#E2E8F0", pad=5)
        ax_r1.legend(loc="upper right", fontsize=6.5, facecolor="#0F172A", edgecolor="#334155", labelcolor="#E2E8F0")

        # Panel R2: Physical Silicon Strip (191,488 SwiGLU Columns & 416 W_OV Heads)
        ax_r2.set_xlim(0, 100)
        ax_r2.set_ylim(0, 100)
        ax_r2.set_xticks([])
        ax_r2.set_yticks([])
        ax_r2.set_title("Physical Silicon Binding (SwiGLU W_down & W_OV Heads)", fontsize=8.3, fontweight="bold", color="#E2E8F0", pad=5)

        rng_c = np.random.default_rng(909)
        nx = np.linspace(6, 94, 26)
        ny = np.linspace(22, 84, 5)
        gx_c, gy_c = np.meshgrid(nx, ny)
        gx_f = gx_c.ravel()
        gy_f = gy_c.ravel()
        active_idx = {7, 19, 34, 61, 88, 106, 118}
        cols_c = []
        sizes_c = []
        for idx_c in range(len(gx_f)):
            if idx_c in active_idx:
                cols_c.append("#FBBF24" if circuit_glow > 0.2 else "#38BDF8")
                sizes_c.append(26.0 + 38.0 * circuit_glow)
            else:
                cols_c.append("#1E293B")
                sizes_c.append(12.0)
        ax_r2.scatter(gx_f, gy_f, s=sizes_c, c=cols_c, edgecolors="none")
        status_line = (
            "ACTIVE: Llama L24:N2273 (100.5x) · W_OV L16:H30 (13.1x) -> 148 KB LoRA (42 ms)"
            if circuit_glow > 0.25
            else "0.22% SwiGLU Neurons (59.99x) & 0.78% W_OV Relay Heads (6.31x ECCS->ECCS)"
        )
        ax_r2.text(50, 7.5, status_line, ha="center", va="center", fontsize=6.6, family="monospace", color="#FBBF24" if circuit_glow > 0.25 else "#94A3B8")

        # Progress bar along very bottom
        prog_ax = fig.add_axes([0.04, 0.035, 0.925, 0.016], facecolor="#1E293B")
        prog_ax.set_xlim(0, 15.0)
        prog_ax.set_ylim(0, 1)
        prog_ax.set_xticks([])
        prog_ax.set_yticks([])
        for sp in prog_ax.spines.values():
            sp.set_visible(False)
        prog_ax.barh([0.5], [t], height=1.0, color=accent)

        frame_path = tmp_dir / f"frame_{f_idx:04d}.png"
        fig.savefig(frame_path, dpi=100)
        plt.close(fig)

        if f_idx in (30, 165, 315, 375):
            kf = tmp_dir / f"keyframe_{f_idx:04d}.png"
            shutil.copy2(frame_path, kf)
            saved_keyframes.append(kf)

    return saved_keyframes


def main() -> None:
    OUT_MP4.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = Path(tempfile.mkdtemp(prefix="eccs_vid_"))
    try:
        keyframes = render_all_frames(tmp_dir, n_frames=450, fps=30)
        for kf in keyframes:
            shutil.copy2(kf, ROOT / "eccs_wiki" / "static" / "brand" / kf.name)
        cmd = [
            "/opt/homebrew/bin/ffmpeg",
            "-y",
            "-framerate",
            "30",
            "-i",
            str(tmp_dir / "frame_%04d.png"),
            "-c:v",
            "libx264",
            "-preset",
            "slow",
            "-crf",
            "20",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(OUT_MP4),
        ]
        subprocess.run(cmd, check=True, capture_output=True)
        print(f"[OK] Rendered {OUT_MP4.relative_to(ROOT)} ({OUT_MP4.stat().st_size / 1024:.1f} KB)")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
