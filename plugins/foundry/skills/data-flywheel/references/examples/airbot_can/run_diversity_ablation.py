"""CLI for the AIRBOT can six-arm diversity ablation.

Runs the same training seeds, held-out seeds, recipe and frozen judge for the
``baseline``, ``adatempo``, ``mimicgen``, ``both``, ``graspgenx`` and ``all``
arms (``all`` = adatempo + mimicgen + graspgenx).  See
``experiments/diversity-ablation-20261227/SPEC.md`` and
``diversity_ablation.py`` for the implementation.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from diversity_ablation import (  # noqa: E402
    ARMS,
    DEFAULT_ABLATION_OUTPUT_DIR,
    parse_arms,
    run_diversity_ablation,
)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--asset-dir",
        type=Path,
        default=None,
        help=(
            "SimReady can MJCF folder (properties.json + can.xml/model.xml); "
            "default resolves or prepares the asset-intake cache"
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_ABLATION_OUTPUT_DIR,
        help=f"output folder (default: {DEFAULT_ABLATION_OUTPUT_DIR}); must be empty",
    )
    parser.add_argument(
        "--arms",
        default=",".join(ARMS),
        help=f"comma-separated arms (default: {','.join(ARMS)})",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help=(
            "pipeline smoke scale: first 6 train seeds, first 3 held-out seeds, "
            "training seed 17 only, updates=50; every artifact is marked smoke"
        ),
    )
    return parser


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        args.arms = parse_arms(args.arms)
    except ValueError as exc:
        parser.error(str(exc))
    return args


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    results = run_diversity_ablation(
        asset_dir=args.asset_dir,
        output_dir=args.output_dir,
        arms=args.arms,
        smoke=args.smoke,
    )
    print(f"smoke: {results['smoke']}")
    for arm in results["arms"]:
        pooled = results["students"][arm]["pooled"]
        print(
            f"{arm}: held-out {pooled['successes']}/{pooled['trials']} "
            f"({100.0 * pooled['success_rate']:.2f}%)"
        )
    print(f"results: {Path(args.output_dir) / 'results.json'}")
    print(f"report: {Path(args.output_dir) / 'report.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
