"""Closed-loop data-flywheel runner for the AIRBOT Play + G2 can example.

One command runs the full P0-2/P0-1 pipeline:

1. validate the fixed training seeds (the held-out seed file is not read until
   all 12 final student checkpoints have been trained and locked);
2. collect 200 clean demonstrations and admit every one by exact replay;
3. score clean episodes with the user-authored frozen judge (labels live in a
   separate ``labels.json``, never in trajectory arrays);
4. build noise30, subset25 and mixed_fail (60 real failed demonstrations);
5. train the fixed BC recipe for 4 datasets x 3 training seeds;
6. evaluate all 12 students on the 50 held-out seeds;
7. write ``results.json`` and ``wilson_table.md``.

The CLI defaults are the full experiment scale; do not shrink them.
Implementation is split across ``closed_loop_common.py``, ``closed_loop_data.py``,
``closed_loop_student.py``, ``closed_loop_report.py`` and
``closed_loop_pipeline.py``; this module is the single CLI entry point and
re-exports the helpers for callers and tests.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Sequence

from closed_loop_common import (  # noqa: F401
    CAN_ASSET,
    CAN_MJCF_CACHE_NAME,
    CAN_REVISION,
    DATASETS,
    DEFAULT_OUTPUT_DIR,
    FAILURE_COUNT,
    FAILURE_SEEDS_PER_TYPE,
    FAILURE_TYPES,
    FORBIDDEN_LABEL_KEYS,
    HELD_OUT_SEED_COUNT,
    HELD_OUT_SEEDS_FILE,
    HERE,
    MIX_SEED,
    NOISE_FRACTION,
    NOISE_RNG_TAG,
    RECIPE_SETTINGS,
    SCRIPTS_DIR,
    SKILLS_DIR,
    STEPS,
    SUBSET_COUNT,
    SUBSET_SELECTION_SEED,
    TRAIN_SEED_COUNT,
    TRAIN_SEEDS_FILE,
    TRAINING_SEEDS,
    expected_dataset_episodes,
    failure_seed_plan,
    load_can_task_module,
    load_held_out_seeds,
    load_train_seeds,
    resolve_asset_dir,
    validate_seed_lists,
    validate_seed_values,
)
from closed_loop_data import (  # noqa: F401
    Task,
    assert_no_task_labels,
    bind_failure_expert,
    build_failures_dataset,
    build_mixed_dataset,
    build_noise30_dataset,
    build_subset25_dataset,
    collect_clean_dataset,
    dataset_manifest_info,
    score_episode,
    sha256,
    verify_replay,
    write_dataset_labels,
    write_json,
)
from closed_loop_pipeline import run_pipeline
from closed_loop_report import (  # noqa: F401
    aggregate_evaluation,
    build_dataset_info,
    build_provenance,
    build_results_payload,
    build_student_data_payload,
    render_wilson_table,
    source_hashes,
)
from closed_loop_student import (  # noqa: F401
    configure_torch_determinism,
    decode_student_action,
    evaluate_locked_models,
    load_locked_models,
    load_student_dataset,
    make_student_policy,
    train_students,
)
from evaluate import wilson  # noqa: F401
from frozen_judge import verify_frozen  # noqa: F401


def run_closed_loop(
    asset_dir: Path | None = None,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    *,
    progress: bool = True,
) -> dict[str, Any]:
    return run_pipeline(asset_dir, output_dir, progress=progress)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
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
        default=DEFAULT_OUTPUT_DIR,
        help=f"output folder (default: {DEFAULT_OUTPUT_DIR})",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    run_closed_loop(asset_dir=args.asset_dir, output_dir=args.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
