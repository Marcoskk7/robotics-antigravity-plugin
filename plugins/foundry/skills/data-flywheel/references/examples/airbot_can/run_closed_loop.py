"""Closed-loop data-flywheel runner for the AIRBOT Play + G2 can example.

One command runs the full P0-2/P0-1 pipeline:

1. validate the fixed training seeds (the held-out seed file is not read until
   all 12 final student checkpoints have been trained and locked);
2. collect 200 clean demonstrations into ``clean.hdf5`` (robomimic layout);
3. admit every demo by exact replay and score the replayed arrays with the
   user-authored frozen judge (labels live in ``clean.labels.json``, never in
   the HDF5);
4. build noise30 (``action_labels/noise30`` in clean.hdf5), subset25
   (``mask/subset25``) and ``mixed_fail.hdf5`` (60 real failed demonstrations);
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
    build_noise30_labels,
    build_subset25_mask,
    collect_clean_dataset,
    dataset_file_info,
    label_dataset,
    labels_path,
    replay_and_score,
    write_labels,
)
from dataset import write_json  # noqa: F401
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
    dataset_source,
    decode_student_action,
    evaluate_locked_models,
    load_locked_models,
    load_student_dataset,
    make_student_policy,
    train_students,
)
from evaluate import wilson  # noqa: F401
from frozen_judge import sha256, verify_frozen  # noqa: F401


def run_closed_loop(
    asset_dir: Path | None = None,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    *,
    progress: bool = True,
    exports: Sequence[str] = (),
) -> dict[str, Any]:
    return run_pipeline(asset_dir, output_dir, progress=progress, exports=exports)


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
    parser.add_argument(
        "--export",
        default="",
        help=(
            "optional comma-separated exports of clean.hdf5 after the run: "
            "lerobot, robomimic_obs (default: none; exports never change the numbers)"
        ),
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    exports = tuple(item.strip() for item in args.export.split(",") if item.strip())
    run_closed_loop(asset_dir=args.asset_dir, output_dir=args.output_dir, exports=exports)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
