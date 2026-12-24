"""Figure 1 (Teaser): Five Persistent Domains + Two-Tier Diagnostic Architecture.

Uses the verified 16:9 covers from ``open-world-bench/assets/covers/``:
  - Sparshoal Survey, Redpine Patrol, Rivetcliff Freight: Blender 4.5.4 LTS, Cycles / OptiX GPU, 1920x1080, 128 samples.
  - Minecraft: native MineStudio/MCU capture (640x360).
  - Mobile manipulation: native MuJoCo RoboCasa recording crop (1152x648).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image
import matplotlib.pyplot as plt
import numpy as np

from data_loaders import DEFAULT_PAPER_FIGS_DIR, resolve_owb_root
from style import (
    C,
    ICML_FULL_W,
    apply_icml_style,
    draw_arrow,
    draw_box,
    save_figure,
)

DOMAINS = [
    {
        "key": "sparshoal",
        "title": "Sparshoal Survey",
        "file": "sparshoal-cover.png",
        "meta": "17–24 milestones · 3.9 km²",
        "focus": "Branching quests & staleness",
        "renderer": "Cycles · 128 spp",
        "accent": C["task"],
    },
    {
        "key": "redpine",
        "title": "Redpine Patrol",
        "file": "redpine-cover.png",
        "meta": "12–24 milestones · 3 skills",
        "focus": "Skill transfer & Tier-2 probes",
        "renderer": "Cycles · 128 spp",
        "accent": C["green"],
    },
    {
        "key": "rivetcliff",
        "title": "Rivetcliff Freight",
        "file": "rivetcliff-cover.png",
        "meta": "15–24 milestones · 3 layers",
        "focus": "Construction, Ascend, reversal",
        "renderer": "Cycles · 128 spp",
        "accent": C["amber"],
    },
    {
        "key": "minecraft",
        "title": "Minecraft",
        "file": "minecraft-cover.png",
        "meta": "10–24 milestones · multi-life",
        "focus": "Tech tree & cross-session",
        "renderer": "Native MineStudio",
        "accent": C["teal"],
    },
    {
        "key": "mobile_manipulation",
        "title": "RoboCasa Kitchen",
        "file": "mobile-manipulation-cover.png",
        "meta": "21–30 milestones · 3 rooms",
        "focus": "Object homes & seat binding",
        "renderer": "Native MuJoCo",
        "accent": C["mem"],
    },
]


def plot_fig1(owb_root: Path, out_pdf: Path) -> tuple[Path, Path]:
    apply_icml_style()
    covers_dir = owb_root / "assets" / "covers"

    # Full-width ICML double-column figure (scaled cleanly in data coords)
    fig = plt.figure(figsize=(ICML_FULL_W * 1.45, 4.95), dpi=300)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0.0, 10.0)
    ax.set_ylim(0.0, 5.05)
    ax.axis("off")

    # Subtle header band
    ax.text(
        0.14, 4.86,
        "FIVE PERSISTENT EMBODIED DOMAINS",
        fontsize=8.2, fontweight="bold", color=C["slate"], ha="left", va="center",
    )

    # Top strip: 5 equal-width 16:9 domain cards
    n = len(DOMAINS)
    left_m, right_m, gap = 0.14, 0.14, 0.14
    card_w = (10.0 - left_m - right_m - gap * (n - 1)) / n  # ~1.832
    img_pad = 0.045
    img_w = card_w - 2 * img_pad
    img_h = img_w * (9.0 / 16.0)  # exact 16:9
    # Convert data-space aspect to figure-space aspect so 16:9 stays undistorted!
    # Data aspect ratio: (10.0 / (ICML_FULL_W * 1.45)) vs (5.05 / 4.95)
    fig_w, fig_h = fig.get_size_inches()
    data_w_per_in = 10.0 / fig_w
    data_h_per_in = 5.05 / fig_h
    img_h_data = (img_w / data_w_per_in) * (9.0 / 16.0) * data_h_per_in

    card_top = 4.68
    img_top = card_top - 0.05
    img_bot = img_top - img_h_data
    card_bot = img_bot - 0.72

    provenance = {"covers": []}

    for idx, dom in enumerate(DOMAINS):
        cx = left_m + idx * (card_w + gap)
        draw_box(ax, cx, card_bot, card_w, card_top - card_bot,
                 fc="#FFFFFF", ec=C["line"], lw=0.95, r=0.08, zorder=2)

        # Render cover image in an inset axes aligned to the exact card box
        img_path = covers_dir / dom["file"]
        im = Image.open(img_path).convert("RGB")
        provenance["covers"].append({
            "domain": dom["key"],
            "file": str(img_path),
            "size": list(im.size),
            "renderer": dom["renderer"],
        })
        ax_img = fig.add_axes([
            (cx + img_pad) / 10.0,
            img_bot / 5.05,
            img_w / 10.0,
            img_h_data / 5.05,
        ])
        ax_img.imshow(np.asarray(im))
        ax_img.set_xticks([])
        ax_img.set_yticks([])
        for sp in ax_img.spines.values():
            sp.set_edgecolor(C["rule"])
            sp.set_linewidth(0.6)

        # Accent bar + text below image
        ax.plot([cx + 0.07, cx + 0.25], [img_bot - 0.14, img_bot - 0.14],
                color=dom["accent"], lw=2.4, solid_capstyle="round", zorder=5)
        ax.text(cx + 0.31, img_bot - 0.145, dom["title"],
                fontsize=7.7, fontweight="bold", color=C["ink"], ha="left", va="center", zorder=5)
        ax.text(cx + 0.07, img_bot - 0.38, dom["meta"],
                fontsize=6.15, fontweight="bold", color=C["sub"], ha="left", va="center", zorder=5)
        ax.text(cx + 0.07, img_bot - 0.58, dom["focus"],
                fontsize=6.35, color=C["muted"], ha="left", va="center", zorder=5)

    # Divider label for bottom architecture strip
    bot_top = 2.48
    bot_h = 2.26
    bot_y = bot_top - bot_h
    ax.plot([0.14, 9.86], [2.72, 2.72], color=C["rule"], lw=0.85)
    ax.text(
        0.14, 2.59,
        "TWO-TIER EVALUATION & HOST-ONLY DIAGNOSTICS",
        fontsize=8.2, fontweight="bold", color=C["slate"], ha="left", va="center",
    )

    # Card 1: Tier 1 Integrated Tasks
    c1x, c1w = 0.14, 2.95
    draw_box(ax, c1x, bot_y, c1w, bot_h, fc=C["task_bg"], ec=C["task"], lw=1.1, r=0.10, zorder=2)
    draw_box(ax, c1x + 0.12, bot_top - 0.34, 1.95, 0.24, fc=C["task"], ec="none", r=0.10, zorder=4)
    ax.text(c1x + 0.12 + 0.975, bot_top - 0.22, "TIER 1 · INTEGRATED TASKS",
            fontsize=6.7, fontweight="bold", color="#FFFFFF", ha="center", va="center", zorder=5)
    t1_lines = [
        ("Ecological multi-hour tasks", "10 tasks across 5 domains, 10–30 milestones"),
        ("Realistic memory pressure", "Staleness, skill transfer, and cross-session recall"),
        ("Partial observability", "No waypoint oracle; oracle-calibrated budgets"),
        ("Checkpoint banks", "Bit-identical mid-task starts for late milestones"),
    ]
    yy = bot_top - 0.54
    for lead, desc in t1_lines:
        ax.text(c1x + 0.14, yy, f"• {lead}", fontsize=6.9, fontweight="bold", color=C["ink"], ha="left", va="top")
        ax.text(c1x + 0.24, yy - 0.18, desc, fontsize=6.35, color=C["sub"], ha="left", va="top")
        yy -= 0.43

    # Card 2: Tier 2 5D Memory Probes
    c2x, c2w = 3.36, 3.24
    draw_box(ax, c2x, bot_y, c2w, bot_h, fc=C["mem_bg"], ec=C["mem"], lw=1.1, r=0.10, zorder=2)
    draw_box(ax, c2x + 0.12, bot_top - 0.34, 2.25, 0.24, fc=C["mem"], ec="none", r=0.10, zorder=4)
    ax.text(c2x + 0.12 + 1.125, bot_top - 0.22, "TIER 2 · 5D MEMORY PROBES",
            fontsize=6.7, fontweight="bold", color="#FFFFFF", ha="center", va="center", zorder=5)

    # Five dimension pills inside Tier 2 card
    dims = [
        ("Working", "load · rev", C["task"]),
        ("Episodic", "delay · lure", C["mem"]),
        ("Spatial", "route · decoy", C["green"]),
        ("Semantic", "rule · conflict", C["amber"]),
        ("Procedural", "steps · branch", C["teal"]),
    ]
    pill_y = bot_top - 0.90
    pill_gap = 0.06
    pill_w = (c2w - 0.24 - pill_gap * 4) / 5
    for i, (dname, dsub, dcol) in enumerate(dims):
        px = c2x + 0.12 + i * (pill_w + pill_gap)
        draw_box(ax, px, pill_y, pill_w, 0.46, fc="#FFFFFF", ec=dcol, lw=0.95, r=0.06, zorder=4)
        ax.text(px + pill_w / 2, pill_y + 0.30, dname, fontsize=5.80, fontweight="bold",
                color=dcol, ha="center", va="center", zorder=5)
        ax.text(px + pill_w / 2, pill_y + 0.12, dsub, fontsize=5.15, color=C["muted"],
                ha="center", va="center", zorder=5)

    t2_lines = [
        ("Guided tour → travel delay → test", "1–8 sim min episodes in a shared 3D world"),
        ("Matched controls & window check", "Separates recall from control; flags invalid delays"),
        ("Calibrated & cross-episode", "420 episodes / 2,100 tests; cross-episode recall"),
    ]
    yy = pill_y - 0.14
    for lead, desc in t2_lines:
        ax.text(c2x + 0.14, yy, f"• {lead}", fontsize=6.85, fontweight="bold", color=C["ink"], ha="left", va="top")
        ax.text(c2x + 0.24, yy - 0.18, desc, fontsize=6.3, color=C["sub"], ha="left", va="top")
        yy -= 0.41

    # Card 3: Host-Only Diagnostics & Verification
    c3x, c3w = 6.88, 2.98
    draw_box(ax, c3x, bot_y, c3w, bot_h, fc=C["green_bg"], ec=C["green"], lw=1.1, r=0.10, zorder=2)
    draw_box(ax, c3x + 0.12, bot_top - 0.34, 2.48, 0.24, fc=C["green"], ec="none", r=0.10, zorder=4)
    ax.text(c3x + 0.12 + 1.24, bot_top - 0.22, "DIAGNOSTICS & VERIFICATION",
            fontsize=6.7, fontweight="bold", color="#FFFFFF", ha="center", va="center", zorder=5)
    t3_lines = [
        ("4-Rung Memory Ladder", "Isolates perception, memory & exploration gaps"),
        ("Accumulation degradation", "Tracks R(M) vs. Acc(M | retrieved) as M grows"),
        ("Task & safety diagnostics", "Search vs. exec, milestone cost & local harm"),
        ("Standardized evaluation", "10 memory baselines under deterministic replay"),
    ]
    yy = bot_top - 0.54
    for lead, desc in t3_lines:
        ax.text(c3x + 0.14, yy, f"• {lead}", fontsize=6.9, fontweight="bold", color=C["ink"], ha="left", va="top")
        ax.text(c3x + 0.24, yy - 0.18, desc, fontsize=6.35, color=C["sub"], ha="left", va="top")
        yy -= 0.43

    # Connecting arrows between Tier 1 / Tier 2 / Diagnostics
    mid_y = bot_y + bot_h / 2
    draw_arrow(ax, c1x + c1w + 0.02, mid_y, c2x - 0.03, mid_y, color=C["slate_light"], lw=1.4, ms=10)
    draw_arrow(ax, c2x + c2w + 0.02, mid_y, c3x - 0.03, mid_y, color=C["slate_light"], lw=1.4, ms=10)

    # Save provenance sidecar alongside output
    out_pdf = Path(out_pdf)
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    prov_path = out_pdf.with_suffix(".provenance.json")
    prov_path.write_text(json.dumps(provenance, indent=2) + "\n")

    return save_figure(fig, out_pdf, tight=True)


def main():
    p = argparse.ArgumentParser(description="Generate Figure 1 (Teaser) for Open-World Bench.")
    p.add_argument("--owb-root", type=Path, default=None, help="Path to open-world-bench repository.")
    p.add_argument("--output", type=Path, default=DEFAULT_PAPER_FIGS_DIR / "fig1_teaser.pdf")
    args = p.parse_args()
    pdf, png = plot_fig1(resolve_owb_root(args.owb_root), args.output)
    print(f"Wrote {pdf} and {png}")


if __name__ == "__main__":
    main()
