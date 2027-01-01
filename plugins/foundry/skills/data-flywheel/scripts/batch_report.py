"""Task-agnostic one-page batch report: keyframe mosaic, headline numbers, failure taxonomy.

Keyframes are rendered with the pluggable frame renderers of ``renderers.py``
(``auto``: mjrf, then blender, then mujoco) while *replaying* a trajectory, so
an image can never show a state the episode did not reach:

* HDF5 demos (``clean.hdf5``, ``failures.hdf5``) go through the shared
  ``replay.replay_demo``: it restores ``states[0]``, executes only the stored
  ``actions`` and checks the full integration state against ``states[t + 1]``
  / ``final_state`` after every control step (|err| < 1e-12);
* closed-loop student rollouts (not stored as demos) are replayed from their
  ``initial_integration_state`` with only the recorded ``ctrl``, checking
  ``qpos`` against the rollout's recorded ``qpos`` at every rendered frame.

On macOS the default CGL backend works without ``MUJOCO_GL``; on a
headless Linux box set ``MUJOCO_GL=egl`` (GPU) or ``MUJOCO_GL=osmesa`` (CPU).

The report is Markdown plus PNG files, so it renders offline in any Markdown
viewer. Nothing here knows a robot or task: examples supply the model, camera,
the episodes to show and their categories.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from dataset import STATE_SPEC, read_demo, read_meta
from evaluate import wilson
from renderers import make_renderer
from replay import control_substeps, replay_demo
from task import Task

FRAME_WIDTH = 240
FRAME_HEIGHT = 180
LABEL_WIDTH = 230
REPLAY_THRESHOLD = 1e-12
BACKGROUND = (255, 255, 255)
TEXT = (20, 20, 20)


@dataclass(frozen=True)
class Camera:
    """Free camera for ``mujoco.MjvCamera`` (degrees, metres)."""

    lookat: tuple[float, float, float]
    distance: float
    azimuth: float
    elevation: float


@dataclass(frozen=True)
class EpisodeRow:
    """One mosaic row: a label plus either an HDF5 demo or rollout arrays.

    ``source = (hdf5_path, demo_name)`` replays a stored demo via
    ``replay.replay_demo``; ``arrays`` (with ``ctrl``, ``qpos`` and
    ``initial_integration_state``) replays a closed-loop rollout.
    """

    label: str
    arrays: Mapping[str, np.ndarray] | None = None
    source: tuple[Path, str] | None = None


def keyframe_indices(controls: int, count: int) -> list[int]:
    """Evenly spaced state indices in ``[0, controls]`` (first and last included)."""
    if controls < 1 or count < 2:
        raise ValueError("need at least one control step and two keyframes")
    return sorted({int(round(i)) for i in np.linspace(0, controls, count)})


def _free_camera(camera: Camera) -> Any:
    vcam = mujoco.MjvCamera()
    vcam.type = mujoco.mjtCamera.mjCAMERA_FREE
    vcam.lookat[:] = camera.lookat
    vcam.distance = camera.distance
    vcam.azimuth = camera.azimuth
    vcam.elevation = camera.elevation
    return vcam


def _wanted(indices: Sequence[int], controls: int) -> list[int]:
    wanted = sorted(set(int(i) for i in indices))
    if not wanted or wanted[0] < 0 or wanted[-1] > controls:
        raise ValueError(f"keyframe indices out of range [0, {controls}]: {wanted}")
    return wanted


def replay_demo_frames(
    task: Task,
    build_result: tuple[Any, Any, dict[str, Any]],
    path: Path,
    name: str,
    indices: Sequence[int],
    camera: Camera,
    *,
    meta: Mapping[str, Any] | None = None,
    width: int = FRAME_WIDTH,
    height: int = FRAME_HEIGHT,
    renderer: str = "auto",
    appearance: Any = "default",
) -> list[np.ndarray]:
    """Replay HDF5 demo ``name`` with ``replay.replay_demo`` and render state ``indices``.

    Frames ``t < N`` are rendered from the replay's ``render`` callback (state
    ``t``, before ``actions[t]``). Frame ``N`` is rendered from ``final_state``,
    which the strict replay has just matched (|err| < 1e-12). Any
    :class:`replay.ReplayError` propagates.
    """
    model = build_result[0]
    demo = read_demo(path, name)
    wanted = _wanted(indices, len(demo["actions"]))
    vcam = _free_camera(camera)
    frames: dict[int, np.ndarray] = {}
    renderer_obj = make_renderer(model, (), height, width, renderer=renderer, appearance=appearance)
    try:

        def render(model_: Any, data: Any, step: int) -> None:
            if step in wanted:
                renderer_obj.update_scene(data, camera=vcam)
                frames[step] = np.asarray(renderer_obj.render(), dtype=np.uint8).copy()

        hook = getattr(renderer_obj, "begin_episode", None)
        if callable(hook):
            render.begin_episode = hook  # type: ignore[attr-defined]

        meta = meta if meta is not None else read_meta(path)
        replay_demo(task, build_result, demo, meta, render=render)
        if len(demo["actions"]) in wanted:
            data = mujoco.MjData(model)
            mujoco.mj_setState(model, data, demo["final_state"], STATE_SPEC)
            mujoco.mj_forward(model, data)
            renderer_obj.update_scene(data, camera=vcam)
            frames[len(demo["actions"])] = np.asarray(renderer_obj.render(), dtype=np.uint8).copy()
    finally:
        close = getattr(renderer_obj, "close", None)
        if callable(close):
            close()
    return [frames[i] for i in wanted]


def replay_frames(
    model: Any,
    arrays: Mapping[str, np.ndarray],
    control_dt: float,
    indices: Sequence[int],
    camera: Camera,
    *,
    width: int = FRAME_WIDTH,
    height: int = FRAME_HEIGHT,
    threshold: float = REPLAY_THRESHOLD,
    renderer: str = "auto",
    appearance: Any = "default",
) -> list[np.ndarray]:
    """Replay rollout ``arrays['ctrl']`` and render RGB frames at state ``indices``.

    For closed-loop rollouts that are not stored as HDF5 demos; each rendered
    frame's ``qpos`` must match ``arrays['qpos']``.
    """
    ratio = control_substeps(control_dt, float(model.opt.timestep))
    ctrl = np.asarray(arrays["ctrl"])
    wanted = _wanted(indices, len(ctrl))
    recorded_qpos = np.asarray(arrays["qpos"])
    data = mujoco.MjData(model)
    mujoco.mj_setState(
        model, data, arrays["initial_integration_state"], mujoco.mjtState.mjSTATE_INTEGRATION
    )
    mujoco.mj_forward(model, data)
    vcam = _free_camera(camera)
    frames: dict[int, np.ndarray] = {}
    renderer_obj = make_renderer(model, (), height, width, renderer=renderer, appearance=appearance)
    try:
        for index in range(wanted[-1] + 1):
            if index > 0:
                data.ctrl[:] = ctrl[index - 1]
                for _ in range(ratio):
                    mujoco.mj_step(model, data)
                mujoco.mj_forward(model, data)
            if index not in wanted:
                continue
            error = float(np.max(np.abs(data.qpos - recorded_qpos[index])))
            if not error < threshold:
                raise RuntimeError(
                    f"replay diverged from recorded qpos at state {index}: {error:.3e}"
                )
            renderer_obj.update_scene(data, camera=vcam)
            frames[index] = np.asarray(renderer_obj.render(), dtype=np.uint8).copy()
    finally:
        close = getattr(renderer_obj, "close", None)
        if callable(close):
            close()
    return [frames[i] for i in wanted]


def _font(size: int) -> ImageFont.ImageFont:
    return ImageFont.load_default(size=size)


def labelled_row(
    label: str,
    frames: Sequence[np.ndarray],
    captions: Sequence[str],
) -> Image.Image:
    """Label column on the left, frames left-to-right with a caption under each."""
    if not frames or len(frames) != len(captions):
        raise ValueError("frames and captions must be non-empty and the same length")
    height, width = frames[0].shape[:2]
    caption_h = 18
    row = Image.new("RGB", (LABEL_WIDTH + width * len(frames), height + caption_h), BACKGROUND)
    draw = ImageDraw.Draw(row)
    draw.multiline_text((6, 6), label, fill=TEXT, font=_font(14), spacing=3)
    for column, (frame, caption) in enumerate(zip(frames, captions)):
        x = LABEL_WIDTH + column * width
        row.paste(Image.fromarray(frame), (x, 0))
        draw.text((x + 4, height + 2), caption, fill=TEXT, font=_font(12))
    return row


def stack_rows(rows: Sequence[Image.Image], title: str = "") -> Image.Image:
    """Stack rows vertically with a one-line title and 4 px separators."""
    if not rows:
        raise ValueError("no rows to stack")
    title_h = 28 if title else 0
    width = max(row.width for row in rows)
    height = title_h + sum(row.height + 4 for row in rows)
    sheet = Image.new("RGB", (width, height), BACKGROUND)
    if title:
        ImageDraw.Draw(sheet).text((6, 5), title, fill=TEXT, font=_font(16))
    y = title_h
    for row in rows:
        sheet.paste(row, (0, y))
        y += row.height + 4
    return sheet


def render_episode_row(
    task: Task,
    build_result: tuple[Any, Any, dict[str, Any]],
    row: EpisodeRow,
    camera: Camera,
    keyframes: int,
    *,
    meta: Mapping[str, Any] | None = None,
    renderer: str = "auto",
    appearance: Any = "default",
) -> Image.Image:
    """Render one labelled keyframe row for an HDF5 demo or a rollout."""
    if (row.source is None) == (row.arrays is None):
        raise ValueError("EpisodeRow needs exactly one of source or arrays")
    control_dt = task.control_dt
    if row.source is not None:
        path, name = row.source
        controls = int(read_demo(path, name)["num_samples"])
        indices = keyframe_indices(controls, keyframes)
        frames = replay_demo_frames(
            task, build_result, path, name, indices, camera, meta=meta,
            renderer=renderer, appearance=appearance,
        )
    else:
        indices = keyframe_indices(len(row.arrays["ctrl"]), keyframes)
        frames = replay_frames(
            build_result[0], row.arrays, control_dt, indices, camera,
            renderer=renderer, appearance=appearance,
        )
    captions = [f"t={index * control_dt:.1f}s" for index in indices]
    return labelled_row(row.label, frames, captions)


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_") or "row"


def rate_with_ci(successes: int, trials: int) -> dict[str, Any]:
    low, high = wilson(int(successes), int(trials))
    return {
        "successes": int(successes),
        "trials": int(trials),
        "rate": successes / trials,
        "wilson95": [low, high],
    }


def failure_key(conditions: Mapping[str, Any]) -> str:
    """Category for a failed verdict: the failed condition names, in judge order."""
    failed = [name for name, ok in conditions.items() if not bool(ok)]
    return ", ".join(failed) if failed else "(no failed condition)"


def failure_taxonomy(
    records: Sequence[Mapping[str, Any]], groups: Sequence[str]
) -> list[dict[str, Any]]:
    """Count records per ``category`` and ``group``; keep the first record as example.

    ``records`` items need ``category`` and ``group``; anything else is kept on
    the example. Categories are sorted by total count (desc), then name.
    """
    counts: dict[str, Counter] = {}
    examples: dict[str, Mapping[str, Any]] = {}
    for record in records:
        category = str(record["category"])
        counts.setdefault(category, Counter())[str(record["group"])] += 1
        examples.setdefault(category, record)
    rows = [
        {
            "category": category,
            "counts": {group: int(counter.get(group, 0)) for group in groups},
            "total": int(sum(counter.values())),
            "example": dict(examples[category]),
        }
        for category, counter in counts.items()
    ]
    return sorted(rows, key=lambda row: (-row["total"], row["category"]))


def collapse_taxonomy(
    rows: Sequence[Mapping[str, Any]], groups: Sequence[str], keep: int
) -> list[dict[str, Any]]:
    """Keep the ``keep`` largest categories; merge the rest into one row without example."""
    head = [dict(row) for row in rows[:keep]]
    tail = rows[keep:]
    if tail:
        head.append(
            {
                "category": f"other ({len(tail)} categories)",
                "counts": {g: sum(row["counts"][g] for row in tail) for g in groups},
                "total": sum(row["total"] for row in tail),
                "example": None,
            }
        )
    return head


def _pct(value: float) -> str:
    return f"{100.0 * value:.1f}%"


def _ci_cell(cell: Mapping[str, Any]) -> str:
    low, high = cell["wilson95"]
    return (
        f"**{_pct(cell['rate'])}** ({cell['successes']}/{cell['trials']}) "
        f"[{_pct(low)}, {_pct(high)}]"
    )


def headline_lines(headline: Mapping[str, Any]) -> list[str]:
    """Markdown table for the four headline numbers."""
    lines = [
        "| metric | value (Wilson 95% CI) |",
        "|---|---|",
        f"| expert success rate (frozen judge) | {_ci_cell(headline['expert'])} |",
        f"| demonstrations admitted | **{headline['demonstrations']}** |",
        f"| replay pass rate | {_ci_cell(headline['replay'])} |",
    ]
    for name, cell in headline["student"].items():
        lines.append(f"| student held-out success, `{name}` | {_ci_cell(cell)} |")
    return lines


def taxonomy_lines(
    title: str,
    rows: Sequence[Mapping[str, Any]],
    groups: Sequence[str],
    image_dir: str,
) -> list[str]:
    """Markdown table: category, per-group counts, example reference and keyframes."""
    lines = [f"### {title}", ""]
    if not rows:
        return lines + ["No failures.", ""]
    lines.append(
        "| category (failed conditions) | "
        + " | ".join(f"`{group}`" for group in groups)
        + " | total | example | keyframes |"
    )
    lines.append("|---|" + "---:|" * (len(groups) + 1) + "---|---|")
    for row in rows:
        example = row["example"]
        if example is None:
            lines.append(
                f"| {row['category']} | "
                + " | ".join(str(row["counts"][group]) for group in groups)
                + f" | {row['total']} | see `student_evaluation.json` / `*.labels.json` | — |"
            )
            continue
        lines.append(
            f"| `{row['category']}` | "
            + " | ".join(str(row["counts"][group]) for group in groups)
            + f" | {row['total']} | {example.get('ref', '')} | "
            + f"![{row['category']}]({image_dir}/{example['image']}) |"
        )
    return lines + [""]


def write_image(image: Image.Image, path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path, format="PNG", optimize=True)
    return path


# --------------------------------------------------------------------------
# Driver for the closed-loop output layout (``clean.hdf5`` +
# ``clean.labels.json``, ``failures.hdf5`` + ``failures.labels.json``,
# ``results.json``, ``student_evaluation.json``) shared by the examples.
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class ReportInputs:
    """Everything the driver needs from an example; no task knowledge here.

    ``rollout_student(dataset, training_seed, seed) -> (arrays, success)``
    re-runs one held-out evaluation with the locked checkpoint and re-scores it
    with the frozen judge, so student keyframes come from a replayable rollout.
    """

    title: str
    output_dir: Path
    task: Task
    build_result: tuple[Any, Any, dict[str, Any]]
    camera: Camera
    rollout_student: Any
    keyframes: int = 6
    demo_rows: int = 2
    max_categories: int = 5


def _read_json(path: Path) -> Any:
    return json.loads(Path(path).read_text())


def _labels(path: Path) -> list[dict[str, Any]]:
    """Judge labels sidecar of ``path`` (``clean.hdf5`` -> ``clean.labels.json``)."""
    path = Path(path)
    return _read_json(path.with_name(path.stem + ".labels.json"))["episodes"]


def headline_numbers(output_dir: Path) -> dict[str, Any]:
    results = _read_json(Path(output_dir) / "results.json")
    labels = results["datasets"]["clean"]["labels"]
    replay = results["datasets"]["clean"]["replay"]
    return {
        "expert": rate_with_ci(labels["successes"], labels["episodes"]),
        "demonstrations": int(results["demonstration_count"]),
        "replay": rate_with_ci(replay["accepted"], replay["episodes"]),
        "student": {
            row["dataset"]: rate_with_ci(row["successes"], row["trials"])
            for row in results["held_out_rows"]
        },
        "all_degraded_gap_at_least_20pp": bool(results["all_degraded_gap_at_least_20pp"]),
        "replay_max_error": float(replay["max_error"]),
    }


def _student_failures(output_dir: Path) -> tuple[list[dict[str, Any]], list[str]]:
    evaluation = _read_json(Path(output_dir) / "student_evaluation.json")
    records, groups = [], []
    for model_record in evaluation["models"]:
        dataset = model_record["dataset"]
        if dataset not in groups:
            groups.append(dataset)
        for episode in model_record["episodes"]:
            if bool(episode["success"]):
                continue
            records.append(
                {
                    "category": failure_key(episode["conditions"]),
                    "group": dataset,
                    "dataset": dataset,
                    "training_seed": int(model_record["training_seed"]),
                    "seed": int(episode["seed"]),
                }
            )
    return records, groups


def _injected_failures(output_dir: Path) -> tuple[list[dict[str, Any]], list[str]]:
    labels = _labels(Path(output_dir) / "failures.hdf5")
    groups = list(dict.fromkeys(label["failure_type"] for label in labels))
    records = [
        {
            "category": f"{label['failure_type']}: {failure_key(label['conditions'])}",
            "group": label["failure_type"],
            "demo": str(label["demo"]),
            "seed": int(label["seed"]),
        }
        for label in labels
        if not bool(label["success"])
    ]
    return records, groups


def _first_student_success(output_dir: Path, dataset: str) -> dict[str, Any] | None:
    evaluation = _read_json(Path(output_dir) / "student_evaluation.json")
    for model_record in evaluation["models"]:
        if model_record["dataset"] != dataset:
            continue
        for episode in model_record["episodes"]:
            if bool(episode["success"]):
                return {
                    "dataset": dataset,
                    "training_seed": int(model_record["training_seed"]),
                    "seed": int(episode["seed"]),
                }
    return None


def _student_arrays(inputs: ReportInputs, ref: Mapping[str, Any], expected: bool):
    arrays, success = inputs.rollout_student(
        ref["dataset"], int(ref["training_seed"]), int(ref["seed"])
    )
    if bool(success) != expected:
        raise RuntimeError(f"re-rolled student verdict differs from evaluation record: {ref}")
    return arrays


def _student_ref_text(ref: Mapping[str, Any]) -> str:
    return f"student `{ref['dataset']}` train {ref['training_seed']}, held-out seed {ref['seed']}"


def _render(inputs: ReportInputs, row: EpisodeRow) -> Image.Image:
    return render_episode_row(
        inputs.task, inputs.build_result, row, inputs.camera, inputs.keyframes
    )


def _student_label(ref: Mapping[str, Any], verdict: str) -> str:
    return (
        f"student held-out\n{ref['dataset']} train {ref['training_seed']}\n"
        f"seed {ref['seed']}\njudge: {verdict}"
    )


def _mosaic_rows(
    inputs: ReportInputs, student_taxonomy: Sequence[Mapping[str, Any]]
) -> list[EpisodeRow]:
    clean = Path(inputs.output_dir) / "clean.hdf5"
    clean_labels = {str(label["demo"]): label for label in _labels(clean)}
    rows = []
    for entry in read_meta(clean)["episodes"][: inputs.demo_rows]:
        label = clean_labels[entry["demo"]]
        if int(label["seed"]) != int(entry["seed"]):
            raise ValueError(f"clean.labels.json seed mismatch for {entry['demo']}")
        verdict = "SUCCESS" if label["success"] else "FAIL"
        rows.append(
            EpisodeRow(
                f"expert demo\nclean seed {entry['seed']}\njudge: {verdict}",
                source=(clean, entry["demo"]),
            )
        )
    success_ref = _first_student_success(inputs.output_dir, "clean")
    if success_ref is not None:
        rows.append(
            EpisodeRow(
                _student_label(success_ref, "SUCCESS"),
                arrays=_student_arrays(inputs, success_ref, True),
            )
        )
    if student_taxonomy:
        ref = student_taxonomy[0]["example"]
        rows.append(
            EpisodeRow(
                _student_label(ref, "FAIL"),
                arrays=_student_arrays(inputs, ref, False),
            )
        )
    return rows


def _taxonomy_images(
    inputs: ReportInputs,
    taxonomy: Sequence[dict[str, Any]],
    prefix: str,
    image_dir: Path,
    row_for: Any,
) -> None:
    for row in taxonomy:
        example = row["example"]
        if example is None:
            continue
        name = f"{prefix}_{slug(row['category'])}.png"
        image = _render(inputs, row_for(example))
        write_image(image, image_dir / name)
        example["image"] = name


def _report_markdown(
    inputs: ReportInputs,
    headline: Mapping[str, Any],
    student: tuple[list[dict[str, Any]], list[str]],
    injected: tuple[list[dict[str, Any]], list[str]],
    image_dir_name: str,
) -> str:
    gap = "yes" if headline["all_degraded_gap_at_least_20pp"] else "no"
    lines = [
        f"# {inputs.title} — batch report",
        "",
        "Generated by `batch_report.py` from the closed-loop outputs in this folder. "
        "Every keyframe is rendered with MuJoCo offscreen rendering while replaying the "
        "trajectory with only the recorded actions: HDF5 demos go through `replay.py` "
        "(full integration state checked against the recorded `states` after every "
        "control step, |err| < 1e-12); student rollouts are replayed from their initial "
        "integration state with rendered `qpos` checked against the rollout `qpos` "
        "(|err| < 1e-12). "
        "Student keyframes come from re-running the locked checkpoint and re-scoring "
        "with the frozen judge; the verdict must match `student_evaluation.json`.",
        "",
        "## Headline numbers",
        "",
        *headline_lines(headline),
        "",
        f"Replay max state error: {headline['replay_max_error']:.1e}. "
        f"All degraded groups ≥ 20 pp below `clean`: **{gap}**.",
        "",
        "## Keyframe mosaic",
        "",
        f"![keyframe mosaic]({image_dir_name}/mosaic.png)",
        "",
        "## Failure taxonomy",
        "",
        "Category = the set of frozen-judge conditions that failed, taken from the judge's "
        "own verdict (prefixed by the injected failure type for `failures.hdf5`). Example = first "
        f"failing episode of that category; only the {inputs.max_categories} largest categories "
        "get an example, the rest are summed in `other`.",
        "",
        *taxonomy_lines(
            "Student held-out failures (count per training dataset)",
            student[0],
            student[1],
            image_dir_name,
        ),
        *taxonomy_lines(
            "Injected expert failures in `failures.hdf5` (count per failure type)",
            injected[0],
            injected[1],
            image_dir_name,
        ),
    ]
    return "\n".join(lines) + "\n"


def build_batch_report(inputs: ReportInputs) -> Path:
    """Write ``batch_report.md`` + ``batch_report/*.png`` into ``inputs.output_dir``."""
    out = Path(inputs.output_dir)
    image_dir = out / "batch_report"
    headline = headline_numbers(out)
    student_records, student_groups = _student_failures(out)
    injected_records, injected_groups = _injected_failures(out)
    student_tax = collapse_taxonomy(
        failure_taxonomy(student_records, student_groups), student_groups, inputs.max_categories
    )
    injected_tax = collapse_taxonomy(
        failure_taxonomy(injected_records, injected_groups), injected_groups, inputs.max_categories
    )

    rows = _mosaic_rows(inputs, student_tax)
    mosaic = stack_rows([_render(inputs, row) for row in rows], f"{inputs.title}: keyframes")
    write_image(mosaic, image_dir / "mosaic.png")

    for row in (r for r in student_tax if r["example"] is not None):
        row["example"]["ref"] = _student_ref_text(row["example"])
    _taxonomy_images(
        inputs,
        student_tax,
        "student",
        image_dir,
        lambda ex: EpisodeRow(
            f"student {ex['dataset']}\ntrain {ex['training_seed']}\nseed {ex['seed']}",
            arrays=_student_arrays(inputs, ex, False),
        ),
    )
    for row in (r for r in injected_tax if r["example"] is not None):
        row["example"]["ref"] = (
            f"`failures.hdf5` {row['example']['demo']}, seed {row['example']['seed']} "
            f"({row['example']['group']})"
        )
    _taxonomy_images(
        inputs,
        injected_tax,
        "injected",
        image_dir,
        lambda ex: EpisodeRow(
            f"injected {ex['group']}\nseed {ex['seed']}",
            source=(out / "failures.hdf5", ex["demo"]),
        ),
    )

    path = out / "batch_report.md"
    path.write_text(
        _report_markdown(
            inputs,
            headline,
            (student_tax, student_groups),
            (injected_tax, injected_groups),
            image_dir.name,
        ),
        encoding="utf-8",
    )
    return path
