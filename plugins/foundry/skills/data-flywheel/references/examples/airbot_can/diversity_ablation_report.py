"""Results payload, validation, provenance and one-page markdown report."""

from __future__ import annotations

import datetime as _dt
import json
import platform
import subprocess
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import torch

from diversity_ablation_common import (
    SCHEMA_RESULTS,
    common,
    expected_scale,
    recipe_settings,
    validate_arms,
)
from evaluate import wilson
from frozen_judge import sha256


def summarize_data_side(
    collection: Mapping[str, Mapping[str, Any]],
    metrics: Mapping[str, Any],
    arms: Sequence[str],
) -> dict[str, dict[str, Any]]:
    summary: dict[str, dict[str, Any]] = {}
    for arm in arms:
        stats = collection[arm]
        arm_metrics = metrics["arms"][arm]
        trajectory = arm_metrics["trajectory_vs_baseline"]
        summary[arm] = {
            "episodes": int(stats["episodes"]),
            "first_attempt_pass_rate": float(stats["first_attempt_pass_rate"]),
            "mean_attempts": float(stats["mean_attempts"]),
            "trajectory_deviation_vs_baseline_mean_m": trajectory["mean_m"],
            "trajectory_deviation_vs_baseline_median_m": trajectory["median_m"],
            "phase_steps_std_mean": float(arm_metrics["tempo"]["phase_steps_std_mean"]),
            "phase_steps_std_max": float(arm_metrics["tempo"]["phase_steps_std_max"]),
            "relative_tempo_std_mean_across_phases": float(
                arm_metrics["tempo"]["relative_tempo_std_mean_across_phases"]
            ),
            "ctrl_first_diff_variance_mean": float(
                arm_metrics["action"]["ctrl_first_diff_variance_mean"]
            ),
            "scene_diversity_all_nonempty": bool(
                arm_metrics["scene_diversity"]["all_nonempty"]
            ),
        }
    return summary


def build_results_payload(
    *,
    task_name: str,
    smoke: bool,
    arms: Sequence[str],
    config: Mapping[str, Any],
    collection: Mapping[str, Mapping[str, Any]],
    data_side: Mapping[str, Mapping[str, Any]],
    students: Mapping[str, Mapping[str, Any]],
    provenance: Mapping[str, Any],
) -> dict[str, Any]:
    arm_list = list(arms)
    return {
        "schema": SCHEMA_RESULTS,
        "task": str(task_name),
        "smoke": bool(smoke),
        "arms": arm_list,
        "config": dict(config),
        "collection": {arm: dict(collection[arm]) for arm in arm_list},
        "data_side": {arm: dict(data_side[arm]) for arm in arm_list},
        "students": {arm: dict(students[arm]) for arm in arm_list},
        "provenance": dict(provenance),
    }


def validate_results_payload(
    results: Mapping[str, Any], *, require_formal: bool = False
) -> None:
    if not isinstance(results, Mapping):
        raise ValueError("results must be a mapping")
    smoke = results.get("smoke")
    if not isinstance(smoke, bool):
        raise ValueError("results.smoke must be present and boolean")
    if require_formal and smoke:
        raise ValueError("smoke results are not formal results")
    required_top = {
        "schema",
        "task",
        "smoke",
        "arms",
        "config",
        "collection",
        "data_side",
        "students",
        "provenance",
    }
    missing = required_top - set(results)
    if missing:
        raise ValueError(f"results missing keys: {sorted(missing)}")
    if results["schema"] != SCHEMA_RESULTS:
        raise ValueError(f"unexpected results schema: {results['schema']!r}")
    arms = results["arms"]
    if not isinstance(arms, list) or not arms:
        raise ValueError("results.arms must be a non-empty list")
    if validate_arms(arms) != list(arms):
        raise ValueError("results.arms must be unique and in canonical order")
    scale = expected_scale(smoke)
    config = results["config"]
    if not isinstance(config, Mapping):
        raise ValueError("results.config must be a mapping")
    for key in ("train_seed_count", "held_out_seed_count", "training_seeds", "updates", "max_attempts"):
        if key not in config:
            raise ValueError(f"results.config missing {key}")
    if int(config["train_seed_count"]) != int(scale["train_seed_count"]):
        raise ValueError("results.config train_seed_count does not match the declared scale")
    if int(config["held_out_seed_count"]) != int(scale["held_out_seed_count"]):
        raise ValueError("results.config held_out_seed_count does not match the declared scale")
    if [int(seed) for seed in config["training_seeds"]] != list(scale["training_seeds"]):
        raise ValueError("results.config training_seeds do not match the declared scale")
    if int(config["updates"]) != int(scale["updates"]):
        raise ValueError("results.config updates do not match the declared scale")
    if int(config["max_attempts"]) != int(scale["max_attempts"]):
        raise ValueError("results.config max_attempts does not match the declared scale")
    recipe = config.get("recipe_settings")
    if not isinstance(recipe, Mapping) or dict(recipe) != recipe_settings(smoke):
        raise ValueError("results.config.recipe_settings does not match the fixed recipe")
    collection = results["collection"]
    data_side = results["data_side"]
    students = results["students"]
    if not isinstance(collection, Mapping) or set(collection) != set(arms):
        raise ValueError("results.collection arms mismatch")
    if not isinstance(data_side, Mapping) or set(data_side) != set(arms):
        raise ValueError("results.data_side arms mismatch")
    if not isinstance(students, Mapping) or set(students) != set(arms):
        raise ValueError("results.students arms mismatch")
    expected_trials = len(scale["training_seeds"]) * int(scale["held_out_seed_count"])
    for arm in arms:
        collection_row = collection[arm]
        if int(collection_row.get("episodes", -1)) != int(scale["train_seed_count"]):
            raise ValueError(f"{arm}: collection episodes mismatch")
        failures_by_attempt = collection_row.get("failures_by_attempt")
        if not isinstance(failures_by_attempt, list):
            raise ValueError(f"{arm}: collection failures_by_attempt must be a list")
        for entry in failures_by_attempt:
            if not isinstance(entry, Mapping) or not {"attempt", "total", "reasons"} <= set(entry):
                raise ValueError(f"{arm}: malformed failures_by_attempt entry")
            if not isinstance(entry["reasons"], Mapping):
                raise ValueError(f"{arm}: failures_by_attempt reasons must be a mapping")
        row = data_side[arm]
        if int(row.get("episodes", -1)) != int(scale["train_seed_count"]):
            raise ValueError(f"{arm}: data_side episodes mismatch")
        rate = row.get("first_attempt_pass_rate")
        if rate is None or not 0.0 <= float(rate) <= 1.0:
            raise ValueError(f"{arm}: invalid first_attempt_pass_rate")
        if abs(float(rate) - float(collection_row.get("first_attempt_pass_rate", -1.0))) > 1e-12:
            raise ValueError(f"{arm}: data_side first_attempt_pass_rate mismatch")
        mean_attempts = row.get("mean_attempts")
        if mean_attempts is None or not 1.0 <= float(mean_attempts) <= float(scale["max_attempts"]):
            raise ValueError(f"{arm}: invalid mean_attempts")
        if abs(float(mean_attempts) - float(collection_row.get("mean_attempts", -1.0))) > 1e-12:
            raise ValueError(f"{arm}: data_side mean_attempts mismatch")
        summary = students[arm]
        pooled = summary.get("pooled") if isinstance(summary, Mapping) else None
        if not isinstance(pooled, Mapping):
            raise ValueError(f"{arm}: missing pooled student results")
        if int(pooled.get("trials", -1)) != expected_trials:
            raise ValueError(f"{arm}: pooled trials mismatch")
        successes = int(pooled.get("successes", -1))
        if not 0 <= successes <= expected_trials:
            raise ValueError(f"{arm}: pooled successes out of range")
        ci = pooled.get("wilson95")
        if not isinstance(ci, (list, tuple)) or len(ci) != 2 or float(ci[0]) > float(ci[1]):
            raise ValueError(f"{arm}: invalid pooled Wilson interval")
        if any(abs(float(a) - float(b)) > 1e-12 for a, b in zip(ci, wilson(successes, expected_trials))):
            raise ValueError(f"{arm}: pooled Wilson interval does not match counts")
        models = summary.get("models")
        if not isinstance(models, list) or len(models) != len(scale["training_seeds"]):
            raise ValueError(f"{arm}: model list length mismatch")
        if [int(model.get("training_seed", -1)) for model in models] != list(scale["training_seeds"]):
            raise ValueError(f"{arm}: model training seeds mismatch")
        model_successes = 0
        for model in models:
            if int(model.get("trials", -1)) != int(scale["held_out_seed_count"]):
                raise ValueError(f"{arm}: model trials mismatch")
            count = int(model.get("successes", -1))
            if not 0 <= count <= int(scale["held_out_seed_count"]):
                raise ValueError(f"{arm}: model successes out of range")
            model_successes += count
        if model_successes != successes:
            raise ValueError(f"{arm}: pooled successes do not equal per-model sum")
        diff = summary.get("paired_diff_vs_baseline")
        if arm == "baseline":
            if diff is not None:
                raise ValueError("baseline paired diff must be null")
        elif "baseline" in arms:
            if not isinstance(diff, Mapping):
                raise ValueError(f"{arm}: missing paired diff vs baseline")
            diff_ci = diff.get("ci95")
            if (
                not isinstance(diff_ci, (list, tuple))
                or len(diff_ci) != 2
                or float(diff_ci[0]) > float(diff_ci[1])
            ):
                raise ValueError(f"{arm}: invalid paired diff CI")
            if int(diff.get("n_pairs", -1)) != expected_trials:
                raise ValueError(f"{arm}: paired diff n_pairs mismatch")
        elif diff is not None:
            raise ValueError(f"{arm}: paired diff requires the baseline arm")
    provenance = results["provenance"]
    if not isinstance(provenance, Mapping):
        raise ValueError("results.provenance must be a mapping")
    for key in ("judge_sha256", "train_seeds_sha256", "held_out_seeds_sha256", "git_head", "date_utc"):
        if key not in provenance or provenance[key] in (None, ""):
            raise ValueError(f"results.provenance missing {key}")


def _pct(rate: Any) -> str:
    if rate is None:
        return "—"
    return f"{100.0 * float(rate):.2f}%"


def _num(value: Any, digits: int = 4) -> str:
    if value is None:
        return "—"
    return f"{float(value):.{digits}f}"


def _wilson_cell(ci: Any) -> str:
    if ci is None:
        return "—"
    low, high = ci
    return f"[{100.0 * float(low):.2f}%, {100.0 * float(high):.2f}%]"


def conclusion_line(results: Mapping[str, Any]) -> str:
    smoke = bool(results.get("smoke"))
    arms = list(results.get("arms", []))
    students = results.get("students", {})
    rates: list[tuple[float, str, Mapping[str, Any]]] = []
    for arm in arms:
        pooled = students.get(arm, {}).get("pooled", {})
        rate = pooled.get("success_rate")
        if rate is not None:
            rates.append((float(rate), arm, pooled))
    if not rates:
        return "No student results available; no conclusion."
    top_rate = max(rate for rate, _, _ in rates)
    top_arms = [arm for rate, arm, _ in rates if rate == top_rate]
    top_pooled = next(pooled for rate, _, pooled in rates if rate == top_rate)
    parts = [
        "Highest point estimate: "
        + ", ".join(f"`{arm}`" for arm in top_arms)
        + f" ({top_pooled.get('successes')}/{top_pooled.get('trials')} = {_pct(top_rate)})."
    ]
    baseline = students.get("baseline")
    if baseline is not None:
        baseline_pooled = baseline.get("pooled", {})
        baseline_ci = baseline_pooled.get("wilson95")
        top_ci = top_pooled.get("wilson95")
        if baseline_ci is not None and top_ci is not None:
            overlap = not (
                float(top_ci[1]) < float(baseline_ci[0])
                or float(baseline_ci[1]) < float(top_ci[0])
            )
            parts.append(f"Wilson 95% CI overlap with baseline: {'yes' if overlap else 'no'}.")
        else:
            parts.append("Wilson 95% CI overlap with baseline: unavailable.")
        if top_arms == ["baseline"]:
            parts.append("Baseline remains the top point estimate.")
        diff_notes: list[str] = []
        for arm in top_arms:
            diff = students.get(arm, {}).get("paired_diff_vs_baseline")
            if not isinstance(diff, Mapping):
                continue
            low, high = diff["ci95"]
            excludes_zero = float(low) > 0.0 or float(high) < 0.0
            diff_notes.append(
                f"`{arm}` vs baseline paired diff {100.0 * float(diff['mean']):+.2f} pp "
                f"(95% CI [{100.0 * float(low):+.2f}, {100.0 * float(high):+.2f}] pp, "
                f"excludes 0: {'yes' if excludes_zero else 'no'})"
            )
        if diff_notes:
            parts.append("; ".join(diff_notes) + ".")
        else:
            parts.append("No paired diff vs baseline for the top arm(s).")
    else:
        parts.append("Baseline arm not run; no paired comparison or CI overlap with baseline.")
    parts.append("Descriptive readout only; no causal claim beyond this evaluated contrast.")
    if smoke:
        parts.append("SMOKE run; not formal evidence.")
    return " ".join(parts)


def render_report(results: Mapping[str, Any]) -> str:
    smoke = bool(results.get("smoke"))
    arms = list(results.get("arms", []))
    data_side = results.get("data_side", {})
    students = results.get("students", {})
    config = results.get("config", {})
    provenance = results.get("provenance", {})
    training_seeds = [int(seed) for seed in config.get("training_seeds", [])]
    if smoke:
        lines = [
            "# SMOKE RUN — AIRBOT can diversity ablation (not formal results)",
            "",
            "> **SMOKE**: generated with `--smoke`; numbers validate the pipeline only "
            "and must not be reported as formal results.",
            "",
        ]
    else:
        lines = ["# AIRBOT can diversity ablation — held-out report", ""]
    lines += [
        f"Task: `{results.get('task')}` · arms: "
        + ", ".join(f"`{arm}`" for arm in arms)
        + f" · train seeds: {config.get('train_seed_count')}"
        + f" · held-out seeds: {config.get('held_out_seed_count')}"
        + f" · training seeds: {', '.join(str(seed) for seed in training_seeds)}"
        + f" · updates: {config.get('updates')}",
        "",
        "## Table A — data side (per arm)",
        "",
        "| arm | episodes | first-attempt judge pass rate | mean attempts | "
        "trajectory deviation median (m) | phase-step std mean (steps) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for arm in arms:
        row = data_side.get(arm, {})
        lines.append(
            f"| `{arm}` | {row.get('episodes', '—')} | "
            f"{_pct(row.get('first_attempt_pass_rate'))} | "
            f"{_num(row.get('mean_attempts'), 2)} | "
            f"{_num(row.get('trajectory_deviation_vs_baseline_median_m'), 4)} | "
            f"{_num(row.get('phase_steps_std_mean'), 2)} |"
        )
    lines += [
        "",
        "## Table B — student held-out success rate (frozen judge, closed loop)",
        "",
        "| arm | "
        + " | ".join(f"seed_{seed}" for seed in training_seeds)
        + " | pooled | Wilson 95% CI | paired diff vs baseline (95% CI, pp) |",
        "|---|" + "---:|" * len(training_seeds) + "---:|---|---:|",
    ]
    for arm in arms:
        summary = students.get(arm, {})
        models_by_seed = {
            int(model["training_seed"]): model
            for model in summary.get("models", [])
        }
        cells = []
        for seed in training_seeds:
            model = models_by_seed.get(int(seed))
            if model is None:
                cells.append("—")
            else:
                cells.append(
                    f"{model['successes']}/{model['trials']} "
                    f"({_pct(model.get('success_rate'))})"
                )
        pooled = summary.get("pooled", {})
        pooled_cell = (
            f"{pooled.get('successes')}/{pooled.get('trials')} "
            f"({_pct(pooled.get('success_rate'))})"
        )
        diff = summary.get("paired_diff_vs_baseline")
        if isinstance(diff, Mapping):
            low, high = diff["ci95"]
            diff_cell = (
                f"{100.0 * float(diff['mean']):+.2f} pp "
                f"[{100.0 * float(low):+.2f}, {100.0 * float(high):+.2f}] pp"
            )
        else:
            diff_cell = "—"
        lines.append(
            f"| `{arm}` | "
            + " | ".join(cells)
            + f" | {pooled_cell} | {_wilson_cell(pooled.get('wilson95'))} | {diff_cell} |"
        )
    lines += ["", "## Conclusion", "", conclusion_line(results), "", "## Provenance", ""]
    judge = provenance.get("judge_sha256", {})
    if isinstance(judge, Mapping):
        judge_text = ", ".join(f"`{key}`=`{value}`" for key, value in sorted(judge.items()))
    else:
        judge_text = str(judge)
    lines += [
        f"- judge sha256: {judge_text or '—'}",
        f"- FROZEN.sha256 sha256: `{provenance.get('judge_frozen_sha256', '—')}`",
        f"- train_seeds sha256: `{provenance.get('train_seeds_sha256', '—')}`",
        f"- held_out_seeds sha256: `{provenance.get('held_out_seeds_sha256', '—')}`",
        f"- git HEAD: `{provenance.get('git_head', '—')}`",
        f"- date (UTC): `{provenance.get('date_utc', '—')}`",
        f"- smoke: `{str(smoke).lower()}`",
        f"- asset revisions: {json.dumps(provenance.get('asset_revisions', {}), sort_keys=True)}",
    ]
    return "\n".join(lines) + "\n"


def git_head() -> str:
    try:
        completed = subprocess.run(
            ["git", "-C", str(common.HERE), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return completed.stdout.strip() or "unknown"


def build_provenance(
    ctx: Mapping[str, Any],
    timings: Mapping[str, Any],
    total_start: float,
    held_out_sha: str,
    held_out_seeds_path: Path,
) -> dict[str, Any]:
    return {
        "judge_sha256": dict(ctx["judge_hashes"]),
        "judge_frozen_sha256": sha256(ctx["judge_dir"] / "FROZEN.sha256"),
        "train_seeds_sha256": sha256(ctx["train_seeds_path"]),
        "held_out_seeds_sha256": held_out_sha,
        "train_seeds_path": str(ctx["train_seeds_path"]),
        "held_out_seeds_path": str(held_out_seeds_path),
        "asset_revisions": dict(ctx["task"].asset_revisions),
        "asset_dir": str(ctx["asset_dir"]),
        "asset_properties_sha256": sha256(ctx["asset_dir"] / "properties.json"),
        "git_head": git_head(),
        "date_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "durations_seconds": {
            **dict(timings),
            "total": float(time.perf_counter() - total_start),
        },
        "versions": {
            "python": platform.python_version(),
            "numpy": str(np.__version__),
            "torch": str(torch.__version__),
            "mujoco": str(mujoco.__version__),
            "platform": platform.platform(),
        },
    }
