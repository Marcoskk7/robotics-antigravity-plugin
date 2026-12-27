"""Six-arm diversity ablation orchestration for the AIRBOT Play + G2 can example.

Implements the contract in ``experiments/diversity-ablation-20261227/SPEC.md``:
six arms (``baseline``, ``adatempo``, ``mimicgen``, ``both``, ``graspgenx``,
``all``) on the same 200 training seeds, the same 50 held-out seeds, the same
three student training seeds and the same frozen judge.  Implementation is split across
``diversity_ablation_common.py``, ``diversity_ablation_data.py``,
``diversity_ablation_student.py`` and ``diversity_ablation_report.py``; this
module keeps the pipeline orchestration and re-exports the original names.
"""

from __future__ import annotations

import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from diversity_ablation_common import (  # noqa: F401
    ADATEMPO_CONTACT_RANGE,
    ADATEMPO_DWELL,
    ADATEMPO_FREE_RANGE,
    ADATEMPO_MIN_STEPS,
    ARM_MODALITIES,
    ARMS,
    BOOTSTRAP_RESAMPLES,
    BOOTSTRAP_RNG_SEED,
    CONTACT_PHASES,
    DEFAULT_ABLATION_OUTPUT_DIR,
    FREE_PHASES,
    MAX_ATTEMPTS,
    MIMICGEN_CONFIG,
    SCHEMA_COLLECTION,
    SCHEMA_EVALUATION,
    SCHEMA_METRICS,
    SCHEMA_RESULTS,
    SCHEMA_TRAINING,
    SMOKE_HELD_OUT_SEED_COUNT,
    SMOKE_TRAIN_SEED_COUNT,
    SMOKE_TRAINING_SEEDS,
    SMOKE_UPDATES,
    _DIVERSITY_SCRIPTS,
    _HERE,
    _SKILLS_DIR,
    adatempo_config,
    build_arm_specs,
    build_external_samplers,
    common,
    expected_scale,
    graspgenx_config,
    load_graspgenx_task_module,
    mimicgen_config,
    nominal_phase_steps,
    parse_arms,
    recipe_settings,
    select_held_out_seeds,
    select_train_seeds,
    validate_arms,
    validate_dataset_seeds,
    validate_seed_list,
)
from diversity_ablation_data import (  # noqa: F401
    _GRASPGENX_SCALAR_FIELDS,
    _candidate_task,
    _check_candidate,
    _collection_stats_record,
    _graspgenx_features,
    _load_diversity_module,
    _mimic_features,
    _patch_labels_smoke,
    _scalar_float,
    _variant_dicts,
    _xy_norm,
    collect_arm_dataset,
    compute_diversity_metrics,
    phase_step_counts,
    summarize_action_diffs,
    summarize_tempo,
    summarize_variants,
    trajectory_deviation,
)
from diversity_ablation_data import (  # noqa: F401
    ReplayError,
    assert_no_task_labels,
    collect_episode,
    copy_demos,
    create_file,
    dataset_meta,
    demo_name,
    env_args,
    label_dataset,
    labels_path,
    read_meta,
    replay_file,
    sha256,
    write_json,
)
from diversity_ablation_student import (  # noqa: F401
    _rollout_verdict,
    aggregate_student_evaluation,
    configure_torch_determinism,
    evaluate_locked_students,
    load_student_dataset,
    lock_student_checkpoints,
    make_student_policy,
    paired_bootstrap_diff,
    rollout,
    train_arm_students,
    train_students_all,
    wilson,
)
from diversity_ablation_student import (  # noqa: F401
    build_student,
    normalize,
    save_checkpoint,
    train,
)
from diversity_ablation_report import (  # noqa: F401
    _num,
    _pct,
    _wilson_cell,
    build_provenance,
    build_results_payload,
    conclusion_line,
    git_head,
    render_report,
    summarize_data_side,
    validate_results_payload,
)
from frozen_judge import verify_frozen  # noqa: E402, F401


def _prepare_context(
    asset_dir: Path | None,
    output_dir: Path,
    arms: Sequence[str],
    smoke: bool,
) -> dict[str, Any]:
    output_dir = Path(output_dir)
    if output_dir.exists():
        if not output_dir.is_dir():
            raise NotADirectoryError(f"output path exists and is not a directory: {output_dir}")
        if any(output_dir.iterdir()):
            raise FileExistsError(
                f"output directory must be empty to avoid overwriting: {output_dir}"
            )
    else:
        output_dir.mkdir(parents=True)
    train_seeds_path = common.HERE / common.TRAIN_SEEDS_FILE
    all_train_seeds = common.load_train_seeds(train_seeds_path)
    train_seeds = select_train_seeds(all_train_seeds, smoke)
    resolved_asset_dir = common.resolve_asset_dir(asset_dir)
    can_task = common.load_can_task_module()
    if tuple(can_task.FAILURE_TYPES) != common.FAILURE_TYPES:
        raise ValueError("airbot_can failure types do not match runner constants")
    if int(can_task.STEPS) != int(common.STEPS):
        raise ValueError(
            f"airbot_can STEPS {can_task.STEPS} != runner STEPS {common.STEPS}"
        )
    judge_dir = common.HERE / "judge"
    hashes_before = verify_frozen(judge_dir)
    scorer, scorer_hashes = can_task.make_scorer(judge_dir)
    hashes_after = verify_frozen(judge_dir)
    if hashes_before != hashes_after or scorer_hashes != hashes_after:
        raise ValueError("frozen judge hashes changed while loading")
    task = can_task.make_task(resolved_asset_dir, judge_dir)
    if abs(float(task.control_dt) - float(can_task.CONTROL_DT)) > 1e-12:
        raise ValueError("task control_dt does not match airbot_can CONTROL_DT")
    build_result = task.build()
    specs = build_arm_specs(can_task, arms)
    external_samplers = build_external_samplers(resolved_asset_dir, specs)
    return {
        "output_dir": output_dir,
        "train_seeds_path": train_seeds_path,
        "all_train_seeds": all_train_seeds,
        "train_seeds": train_seeds,
        "asset_dir": resolved_asset_dir,
        "can_task": can_task,
        "judge_dir": judge_dir,
        "judge_hashes": dict(hashes_after),
        "scorer": scorer,
        "task": task,
        "build_result": build_result,
        "specs": specs,
        "external_samplers": external_samplers,
    }


def _trajectory_phase_order(specs: Mapping[str, Mapping[str, Any] | None], can_task: Any) -> list[str]:
    order = list(nominal_phase_steps(can_task))
    for spec in specs.values():
        if not isinstance(spec, Mapping):
            continue
        adatempo = spec.get("adatempo")
        if isinstance(adatempo, Mapping):
            dwell = adatempo.get("dwell")
            if isinstance(dwell, Mapping) and dwell.get("name"):
                name = str(dwell["name"])
                if name not in order:
                    order.append(name)
    return order


def _write_results_and_report(
    ctx: Mapping[str, Any],
    arms: Sequence[str],
    smoke: bool,
    collection_stats: Mapping[str, Mapping[str, Any]],
    metrics: Mapping[str, Any],
    training_seeds: Sequence[int],
    held_out_seeds: Sequence[int],
    held_out_sha: str,
    held_out_seeds_path: Path,
    evaluation_records: Sequence[Mapping[str, Any]],
    timings: Mapping[str, Any],
    total_start: float,
) -> dict[str, Any]:
    settings = recipe_settings(smoke)
    students = aggregate_student_evaluation(
        evaluation_records, arms, training_seeds, held_out_seeds
    )
    data_side = summarize_data_side(collection_stats, metrics, arms)
    config = {
        "max_attempts": MAX_ATTEMPTS,
        "train_seed_count": len(ctx["train_seeds"]),
        "held_out_seed_count": len(held_out_seeds),
        "training_seeds": [int(seed) for seed in training_seeds],
        "updates": int(settings["updates"]),
        "recipe_settings": dict(settings),
        "bootstrap": {
            "rng_seed": BOOTSTRAP_RNG_SEED,
            "resamples": BOOTSTRAP_RESAMPLES,
        },
    }
    provenance = build_provenance(
        ctx, timings, total_start, held_out_sha, held_out_seeds_path
    )
    results = build_results_payload(
        task_name=ctx["task"].name,
        smoke=smoke,
        arms=arms,
        config=config,
        collection=collection_stats,
        data_side=data_side,
        students=students,
        provenance=provenance,
    )
    validate_results_payload(results)
    output_dir = Path(ctx["output_dir"])
    write_json(output_dir / "results.json", results)
    (output_dir / "report.md").write_text(render_report(results), encoding="utf-8")
    return results


def run_diversity_ablation(
    asset_dir: Path | None = None,
    output_dir: Path = DEFAULT_ABLATION_OUTPUT_DIR,
    *,
    arms: Sequence[str] = ARMS,
    smoke: bool = False,
    progress: bool = True,
) -> dict[str, Any]:
    total_start = time.perf_counter()
    selected_arms = validate_arms(arms)
    ctx = _prepare_context(asset_dir, output_dir, selected_arms, smoke)
    output_dir = Path(ctx["output_dir"])
    timings: dict[str, Any] = {}

    stage_start = time.perf_counter()
    collection_stats: dict[str, dict[str, Any]] = {}
    arm_paths: dict[str, Path] = {}
    for arm in selected_arms:
        stats = collect_arm_dataset(
            ctx["task"],
            arm,
            ctx["specs"][arm],
            ctx["train_seeds"],
            output_dir,
            ctx["build_result"],
            ctx["scorer"],
            smoke=smoke,
            progress=progress,
            external_samplers=ctx["external_samplers"],
        )
        collection_stats[arm] = stats
        arm_paths[arm] = output_dir / "datasets" / f"{arm}.hdf5"
    write_json(
        output_dir / "datasets" / "collection_stats.json",
        {
            "schema": SCHEMA_COLLECTION,
            "smoke": bool(smoke),
            "max_attempts": MAX_ATTEMPTS,
            "arms": list(selected_arms),
            "per_arm": collection_stats,
        },
    )
    timings["collection"] = float(time.perf_counter() - stage_start)

    stage_start = time.perf_counter()
    metrics = compute_diversity_metrics(
        ctx["task"],
        ctx["build_result"],
        arm_paths,
        selected_arms,
        expected_seeds=ctx["train_seeds"],
        smoke=smoke,
        phase_order=_trajectory_phase_order(ctx["specs"], ctx["can_task"]),
    )
    for arm in selected_arms:
        evidence = metrics["arms"][arm]["scene_diversity"]
        if not evidence["passes"]:
            raise RuntimeError(f"{arm}: scene.diversity evidence check failed: {evidence}")
    write_json(output_dir / "diversity_metrics.json", metrics)
    timings["diversity_metrics"] = float(time.perf_counter() - stage_start)

    settings = recipe_settings(smoke)
    training_seeds = list(SMOKE_TRAINING_SEEDS if smoke else common.TRAINING_SEEDS)
    stage_start = time.perf_counter()
    training_summary = train_students_all(
        output_dir,
        selected_arms,
        arm_paths,
        ctx["can_task"],
        ctx["task"],
        ctx["build_result"],
        ctx["train_seeds"],
        training_seeds,
        settings,
        smoke=smoke,
        progress=progress,
    )
    timings["training"] = float(time.perf_counter() - stage_start)

    locked = lock_student_checkpoints(
        training_summary,
        output_dir,
        selected_arms,
        training_seeds,
        settings,
        dict(ctx["task"].asset_revisions),
        smoke=smoke,
    )
    if verify_frozen(ctx["judge_dir"]) != ctx["judge_hashes"]:
        raise ValueError("frozen judge hashes changed after student training")

    # Held-out seeds are read only after every checkpoint is trained, locked and verified.
    held_out_seeds_path = common.HERE / common.HELD_OUT_SEEDS_FILE
    all_held_out_seeds = common.load_held_out_seeds(
        held_out_seeds_path, train_seeds=ctx["all_train_seeds"]
    )
    held_out_seeds = select_held_out_seeds(all_held_out_seeds, smoke)
    held_out_sha = sha256(held_out_seeds_path)

    stage_start = time.perf_counter()
    evaluation_records = evaluate_locked_students(
        ctx["task"],
        ctx["can_task"],
        ctx["build_result"],
        arm_paths,
        selected_arms,
        locked,
        held_out_seeds,
        output_dir,
        ctx["scorer"],
        smoke=smoke,
        progress=progress,
    )
    timings["evaluation"] = float(time.perf_counter() - stage_start)
    if verify_frozen(ctx["judge_dir"]) != ctx["judge_hashes"]:
        raise ValueError("frozen judge hashes changed during evaluation")

    return _write_results_and_report(
        ctx,
        selected_arms,
        smoke,
        collection_stats,
        metrics,
        training_seeds,
        held_out_seeds,
        held_out_sha,
        held_out_seeds_path,
        evaluation_records,
        timings,
        total_start,
    )
