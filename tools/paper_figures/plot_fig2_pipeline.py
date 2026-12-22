"""Figure 2: Open-World Bench Evaluation Pipeline.

Regenerates (or syncs) the vector evaluation-pipeline diagram directly from
``open-world-bench/owb/scripts/plot_evaluation_pipeline.py`` into ``figs/fig2_pipeline.pdf``
and ``figs/fig2_pipeline.png``.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import subprocess
import sys

from data_loaders import DEFAULT_PAPER_FIGS_DIR, resolve_owb_root


def plot_fig2(owb_root: Path, out_pdf: Path, *, regenerate: bool = True) -> tuple[Path, Path]:
    out_pdf = Path(out_pdf).resolve()
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    out_png = out_pdf.with_suffix(".png")

    src_script = owb_root / "owb" / "scripts" / "plot_evaluation_pipeline.py"
    src_pdf = owb_root / "assets" / "evaluation" / "evaluation-pipeline.pdf"
    src_png = owb_root / "assets" / "evaluation" / "evaluation-pipeline.png"

    if regenerate and src_script.is_file():
        subprocess.run(
            [sys.executable, str(src_script), "--output", str(out_pdf)],
            check=True,
        )
        # plot_evaluation_pipeline writes matching .png beside --output automatically; verify
        if not out_png.is_file() and src_png.is_file():
            shutil.copy2(src_png, out_png)
    else:
        if not src_pdf.is_file():
            raise FileNotFoundError(f"Missing {src_pdf}; run with --regenerate.")
        shutil.copy2(src_pdf, out_pdf)
        if src_png.is_file():
            shutil.copy2(src_png, out_png)
    return out_pdf, out_png


def main():
    p = argparse.ArgumentParser(description="Generate/sync Figure 2 (Evaluation Pipeline).")
    p.add_argument("--owb-root", type=Path, default=None)
    p.add_argument("--output", type=Path, default=DEFAULT_PAPER_FIGS_DIR / "fig2_pipeline.pdf")
    p.add_argument("--copy-only", action="store_true", help="Copy pre-rendered PDF/PNG instead of re-running script.")
    args = p.parse_args()
    pdf, png = plot_fig2(resolve_owb_root(args.owb_root), args.output, regenerate=not args.copy_only)
    print(f"Wrote {pdf} and {png}")


if __name__ == "__main__":
    main()
