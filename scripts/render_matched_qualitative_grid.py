"""Render the matched multi-row x 6-column qualitative reconstruction grid from a campaign archive."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from utils.replication_artifacts import render_matched_qualitative_grid


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", type=Path, required=True, help="Path to campaign directory")
    parser.add_argument("--seed", type=int, default=None, help="Seed to render (defaults to first completed seed)")
    parser.add_argument("--output-png", type=Path, default=None, help="Optional output PNG path")
    parser.add_argument("--output-csv", type=Path, default=None, help="Optional output CSV manifest path")
    parser.add_argument("--optimized-ckpt", type=Path, default=None, help="Optional Optimized NDL checkpoint path")
    args = parser.parse_args()
    png_path, csv_path = render_matched_qualitative_grid(
        args.campaign,
        seed=args.seed,
        output_png=args.output_png,
        output_csv=args.output_csv,
        optimized_ndl_ckpt=args.optimized_ckpt,
    )
    print(f"Wrote matched qualitative grid to {png_path} and manifest to {csv_path}")


if __name__ == "__main__":
    main()
