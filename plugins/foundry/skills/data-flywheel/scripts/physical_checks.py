"""Reusable physical admission checks for data-flywheel episodes.

Task-agnostic checks that gate clean-success datasets and exports:

* :func:`release_settle` / :func:`check_release_settle`: after an object is
  released it must stay stationary for at least 2 s with linear speed below
  2 mm/s and displacement below 2 mm.
* :func:`hold_confirmed` / :func:`contact_hold_confirmed` /
  :func:`check_grasp_hold`: after a grasp or two-arm handoff, confirm the
  holder actually carries the object (fixed relative pose while it moves, or
  sustained pad contact force).
* :func:`contact_released` / :func:`handoff_confirmed`: confirm the releasing
  gripper no longer bears load during a handoff.

Every check is pure (never mutates its inputs), returns a frozen
:class:`CheckResult`, and raises ``ValueError`` for malformed data. A failed
check means the demo is not a clean success: fix or retry the controller, or
record the demo as an explicit failure. Never edit asset appearance, mass, or
collision geometry to make these checks pass without user approval.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np

EPS = 1e-12
SETTLE_MIN_DURATION_S = 2.0
SETTLE_MAX_SPEED_M_S = 0.002
SETTLE_MAX_DISPLACEMENT_M = 0.002
GRASP_MAX_RELATIVE_DRIFT_M = 0.01
GRASP_MIN_OBJECT_MOTION_M = 0.005
GRASP_MIN_FORCE_N = 0.02


@dataclass(frozen=True)
class CheckResult:
    """Outcome of one physical admission check."""

    passed: bool
    reason: str
    conditions: Mapping[str, bool]
    values: Mapping[str, float]


def _finite_number(
    value: Any,
    name: str,
    *,
    minimum: float | None = None,
    positive: bool = False,
) -> float:
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be a finite number")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite number") from exc
    if not np.isfinite(number):
        raise ValueError(f"{name} must be a finite number")
    if positive and number <= 0:
        raise ValueError(f"{name} must be positive")
    if minimum is not None and number < minimum:
        raise ValueError(f"{name} must be >= {minimum}")
    return number


def _time_series(time_s: Sequence[float], *, name: str = "time_s") -> np.ndarray:
    values = np.asarray(time_s, dtype=float)
    if values.ndim != 1 or values.size < 2:
        raise ValueError(f"{name} must be a 1-D series with at least 2 samples")
    if not np.isfinite(values).all() or not np.all(np.diff(values) > 0):
        raise ValueError(f"{name} must be finite and strictly increasing")
    return values


def _positions(values: Sequence[Sequence[float]], n: int, name: str) -> np.ndarray:
    """Validate ``(N, 3)`` positions or ``(N, 7)`` xyz+wxyz poses; return xyz."""
    array = np.asarray(values, dtype=float)
    if array.ndim != 2 or array.shape[0] != n or array.shape[1] not in (3, 7):
        raise ValueError(f"{name} must have shape ({n}, 3) or ({n}, 7)")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must be finite")
    return array[:, :3]


def _forces(values: Sequence[Sequence[float]], n: int, name: str) -> np.ndarray:
    array = np.asarray(values, dtype=float)
    if array.ndim == 1:
        array = array[:, None]
    if array.ndim != 2 or array.shape[0] != n or array.shape[1] < 1:
        raise ValueError(f"{name} must have shape ({n}, groups)")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must be finite")
    return array


def _optional_gap_limit(max_sample_gap_s: Any) -> float | None:
    if max_sample_gap_s is None:
        return None
    return _finite_number(max_sample_gap_s, "max_sample_gap_s", positive=True)


def _window(
    t: np.ndarray, start_time_s: Any, end_time_s: Any
) -> slice | None:
    start = _finite_number(start_time_s, "start_time_s")
    end = None if end_time_s is None else _finite_number(end_time_s, "end_time_s")
    if end is not None and end < start:
        raise ValueError("end_time_s must be >= start_time_s")
    mask = t >= start - EPS
    if end is not None:
        mask &= t <= end + EPS
    indices = np.flatnonzero(mask)
    if indices.size == 0:
        return None
    return slice(int(indices[0]), int(indices[-1]) + 1)


def _result(
    conditions: Mapping[str, bool], values: Mapping[str, float]
) -> CheckResult:
    clean = {key: bool(value) for key, value in conditions.items()}
    failed = [key for key, value in clean.items() if not value]
    return CheckResult(
        passed=not failed,
        reason="ok" if not failed else ",".join(failed),
        conditions=clean,
        values={key: float(value) for key, value in values.items()},
    )


def _empty_result(keys: Sequence[str], value_keys: Sequence[str], *, gap: bool) -> CheckResult:
    conditions = {key: False for key in keys}
    if gap:
        conditions["sample_gap"] = False
    return _result(
        conditions,
        {key: 0.0 for key in value_keys},
    )


def release_settle(
    time_s: Sequence[float],
    position_m: Sequence[Sequence[float]],
    *,
    release_time_s: float,
    min_duration_s: float = SETTLE_MIN_DURATION_S,
    max_speed_m_s: float = SETTLE_MAX_SPEED_M_S,
    max_displacement_m: float = SETTLE_MAX_DISPLACEMENT_M,
    velocity_m_s: Sequence[Sequence[float]] | None = None,
    max_sample_gap_s: float | None = None,
) -> CheckResult:
    """Confirm a released object stays stationary after ``release_time_s``.

    The post-release window is every sample with ``time_s >= release_time_s``
    (at least two samples). It must span ``min_duration_s`` (default 2 s),
    keep linear speed at or below ``max_speed_m_s`` (default 2 mm/s), and keep
    displacement from the first post-release sample at or below
    ``max_displacement_m`` (default 2 mm). ``velocity_m_s`` may be ``(N, 3)``
    linear velocity or ``(N, 6)`` with angular velocity first and linear
    velocity last (the episode ``can_velocity``/``object_velocity`` layout).
    """
    duration_limit = _finite_number(min_duration_s, "min_duration_s", minimum=0.0)
    speed_limit = _finite_number(max_speed_m_s, "max_speed_m_s", minimum=0.0)
    displacement_limit = _finite_number(
        max_displacement_m, "max_displacement_m", minimum=0.0
    )
    gap_limit = _optional_gap_limit(max_sample_gap_s)
    t = _time_series(time_s)
    pos = _positions(position_m, t.size, "position_m")
    vel = None
    if velocity_m_s is not None:
        raw = np.asarray(velocity_m_s, dtype=float)
        if raw.shape not in ((t.size, 3), (t.size, 6)) or not np.isfinite(raw).all():
            raise ValueError(
                f"velocity_m_s must have shape ({t.size}, 3) or ({t.size}, 6)"
            )
        vel = raw[:, 3:] if raw.shape[1] == 6 else raw
    release_time = _finite_number(release_time_s, "release_time_s")
    # Inputs are checked before the release lookup so malformed series fail loudly.
    indices = np.flatnonzero(t >= release_time - EPS)
    if indices.size == 0:
        conditions = {
            "settle_duration": False,
            "settle_speed": False,
            "settle_displacement": False,
        }
        if gap_limit is not None:
            conditions["sample_gap"] = False
        return _result(
            conditions,
            {
                "release_time_s": release_time,
                "window_samples": 0.0,
                "settle_duration_s": 0.0,
                "max_speed_m_s": 0.0,
                "max_displacement_m": 0.0,
                "max_sample_gap_s": 0.0,
            },
        )
    window = slice(int(indices[0]), int(indices[-1]) + 1)
    tw, pw = t[window], pos[window]
    span = float(tw[-1] - tw[0])
    if tw.size >= 2:
        dt = np.diff(tw)
        speeds = np.linalg.norm(np.diff(pw, axis=0), axis=1) / dt
        gap = float(np.max(dt))
    else:
        speeds = np.zeros(0, dtype=float)
        gap = 0.0
    if vel is not None:
        speeds = np.concatenate([speeds, np.linalg.norm(vel[window], axis=1)])
    max_speed = float(np.max(speeds)) if speeds.size else 0.0
    displacement = float(np.max(np.linalg.norm(pw - pw[0], axis=1)))
    conditions = {
        "settle_duration": tw.size >= 2 and span >= duration_limit - EPS,
        "settle_speed": max_speed <= speed_limit + EPS,
        "settle_displacement": displacement <= displacement_limit + EPS,
    }
    if gap_limit is not None:
        conditions["sample_gap"] = gap <= gap_limit + EPS
    values = {
        "release_time_s": release_time,
        "window_samples": float(tw.size),
        "settle_duration_s": span,
        "max_speed_m_s": max_speed,
        "max_displacement_m": displacement,
        "max_sample_gap_s": gap,
    }
    return _result(conditions, values)


def phase_time(
    episode_arrays: Mapping[str, Any], phase: str, *, boundary: str = "start"
) -> float:
    """Return the state time at the start or end of a named phase.

    Episode arrays label each action step in ``phase_name`` (length ``N``) and
    ``time_s`` has ``N + 1`` state samples; for that layout the end boundary
    resolves to the state after the last action of the phase. Arrays whose
    ``phase_name`` has one entry per state resolve to that state's time.
    """
    if boundary not in ("start", "end"):
        raise ValueError("boundary must be 'start' or 'end'")
    try:
        t = np.asarray(episode_arrays["time_s"], dtype=float)
        names = np.asarray(episode_arrays["phase_name"])
    except (KeyError, TypeError) as exc:
        raise ValueError("episode arrays must provide time_s and phase_name") from exc
    if t.ndim != 1 or t.size < 2:
        raise ValueError("time_s must be a 1-D series with at least 2 samples")
    if names.ndim != 1 or names.size not in (t.size, t.size - 1):
        raise ValueError("phase_name must have one entry per action or per state")
    matches = np.flatnonzero(names == phase)
    if matches.size == 0:
        raise ValueError(f"phase {phase!r} not found in episode arrays")
    step = int(matches[-1] if boundary == "end" else matches[0])
    if boundary == "end" and names.size == t.size - 1:
        step += 1
    return float(t[min(step, t.size - 1)])


def _field_name(
    episode_arrays: Mapping[str, Any],
    explicit: str | None,
    aliases: Sequence[str],
    label: str,
) -> str:
    if explicit is not None:
        if explicit not in episode_arrays:
            raise ValueError(f"episode arrays missing {label} field {explicit!r}")
        return explicit
    for name in aliases:
        if name in episode_arrays:
            return name
    raise ValueError(
        f"episode arrays missing {label} field (tried {', '.join(aliases)})"
    )


def check_release_settle(
    episode_arrays: Mapping[str, Any],
    *,
    release_time_s: float | None = None,
    release_phase: str | None = None,
    pose_field: str | None = None,
    velocity_field: str | None = None,
    min_duration_s: float = SETTLE_MIN_DURATION_S,
    max_speed_m_s: float = SETTLE_MAX_SPEED_M_S,
    max_displacement_m: float = SETTLE_MAX_DISPLACEMENT_M,
    max_sample_gap_s: float | None = None,
) -> CheckResult:
    """Run :func:`release_settle` on replayed episode arrays.

    The object pose comes from ``pose_field`` or the aliases
    ``can_pose``/``object_pose``; an optional velocity field defaults to
    ``can_velocity``/``object_velocity``. Pass exactly one of
    ``release_time_s`` or ``release_phase`` (the end of that phase).
    """
    if (release_time_s is None) == (release_phase is None):
        raise ValueError("pass exactly one of release_time_s or release_phase")
    try:
        t = episode_arrays["time_s"]
    except (KeyError, TypeError) as exc:
        raise ValueError("episode arrays must provide time_s") from exc
    pose_name = _field_name(
        episode_arrays, pose_field, ("can_pose", "object_pose"), "pose"
    )
    pose = _positions(episode_arrays[pose_name], np.asarray(t).size, pose_name)
    if velocity_field is not None:
        _field_name(episode_arrays, velocity_field, (), "velocity")
        velocity = episode_arrays[velocity_field]
    elif "can_velocity" in episode_arrays:
        velocity = episode_arrays["can_velocity"]
    elif "object_velocity" in episode_arrays:
        velocity = episode_arrays["object_velocity"]
    else:
        velocity = None
    release = (
        release_time_s
        if release_time_s is not None
        else phase_time(episode_arrays, release_phase, boundary="end")
    )
    return release_settle(
        t,
        pose,
        release_time_s=release,
        min_duration_s=min_duration_s,
        max_speed_m_s=max_speed_m_s,
        max_displacement_m=max_displacement_m,
        velocity_m_s=velocity,
        max_sample_gap_s=max_sample_gap_s,
    )


def contact_hold_confirmed(
    time_s: Sequence[float],
    pad_forces_n: Sequence[Sequence[float]],
    *,
    start_time_s: float,
    end_time_s: float | None = None,
    min_force_n: float = GRASP_MIN_FORCE_N,
    min_duration_s: float = 0.0,
    max_sample_gap_s: float | None = None,
) -> CheckResult:
    """Confirm a gripper holds an object through sustained pad contact.

    ``pad_forces_n`` is ``(N, G)`` with one column per independent pad group
    (for a parallel jaw, both pads; for a multi-finger hand, each finger
    group). Every group must exceed ``min_force_n`` (default 0.02 N) in every
    window sample after ``start_time_s``.
    """
    force_limit = _finite_number(min_force_n, "min_force_n", minimum=0.0)
    duration_limit = _finite_number(min_duration_s, "min_duration_s", minimum=0.0)
    gap_limit = _optional_gap_limit(max_sample_gap_s)
    t = _time_series(time_s)
    forces = _forces(pad_forces_n, t.size, "pad_forces_n")
    window = _window(t, start_time_s, end_time_s)
    if window is None:
        return _empty_result(
            ("contact_duration", "pad_contact"),
            (
                "window_samples",
                "contact_duration_s",
                "min_abs_force_n",
                "max_abs_force_n",
                "max_sample_gap_s",
            ),
            gap=gap_limit is not None,
        )
    tw = t[window]
    fw = np.abs(forces[window])
    span = float(tw[-1] - tw[0])
    gap = float(np.max(np.diff(tw))) if tw.size >= 2 else 0.0
    conditions = {
        "contact_duration": tw.size >= 2 and span >= duration_limit - EPS,
        "pad_contact": bool(np.all(fw > force_limit)),
    }
    if gap_limit is not None:
        conditions["sample_gap"] = gap <= gap_limit + EPS
    values = {
        "window_samples": float(tw.size),
        "contact_duration_s": span,
        "min_abs_force_n": float(np.min(fw)),
        "max_abs_force_n": float(np.max(fw)),
        "max_sample_gap_s": gap,
    }
    return _result(conditions, values)


def contact_released(
    time_s: Sequence[float],
    pad_forces_n: Sequence[Sequence[float]],
    *,
    start_time_s: float,
    end_time_s: float | None = None,
    max_force_n: float = GRASP_MIN_FORCE_N,
    min_duration_s: float = 0.0,
    max_sample_gap_s: float | None = None,
) -> CheckResult:
    """Confirm every pad group stays at or below ``max_force_n`` (released)."""
    force_limit = _finite_number(max_force_n, "max_force_n", minimum=0.0)
    duration_limit = _finite_number(min_duration_s, "min_duration_s", minimum=0.0)
    gap_limit = _optional_gap_limit(max_sample_gap_s)
    t = _time_series(time_s)
    forces = _forces(pad_forces_n, t.size, "pad_forces_n")
    window = _window(t, start_time_s, end_time_s)
    if window is None:
        return _empty_result(
            ("release_duration", "pads_released"),
            (
                "window_samples",
                "release_duration_s",
                "min_abs_force_n",
                "max_abs_force_n",
                "max_sample_gap_s",
            ),
            gap=gap_limit is not None,
        )
    tw = t[window]
    fw = np.abs(forces[window])
    span = float(tw[-1] - tw[0])
    gap = float(np.max(np.diff(tw))) if tw.size >= 2 else 0.0
    conditions = {
        "release_duration": tw.size >= 2 and span >= duration_limit - EPS,
        "pads_released": bool(np.all(fw <= force_limit + EPS)),
    }
    if gap_limit is not None:
        conditions["sample_gap"] = gap <= gap_limit + EPS
    values = {
        "window_samples": float(tw.size),
        "release_duration_s": span,
        "min_abs_force_n": float(np.min(fw)),
        "max_abs_force_n": float(np.max(fw)),
        "max_sample_gap_s": gap,
    }
    return _result(conditions, values)


def hold_confirmed(
    time_s: Sequence[float],
    object_position_m: Sequence[Sequence[float]],
    gripper_position_m: Sequence[Sequence[float]],
    *,
    start_time_s: float,
    end_time_s: float | None = None,
    min_duration_s: float = 0.0,
    max_relative_drift_m: float = GRASP_MAX_RELATIVE_DRIFT_M,
    min_object_motion_m: float = GRASP_MIN_OBJECT_MOTION_M,
    max_sample_gap_s: float | None = None,
) -> CheckResult:
    """Confirm the object stays fixed to the gripper and moves with it.

    Within the window after ``start_time_s``, the object must move at least
    ``min_object_motion_m`` (default 5 mm, so an untouched static object cannot
    pass) and its offset from the gripper must vary by at most
    ``max_relative_drift_m`` (default 10 mm). An empty grasp (gripper moves,
    object stays) or a slipping grasp fails one or both conditions.
    """
    duration_limit = _finite_number(min_duration_s, "min_duration_s", minimum=0.0)
    drift_limit = _finite_number(
        max_relative_drift_m, "max_relative_drift_m", minimum=0.0
    )
    motion_limit = _finite_number(
        min_object_motion_m, "min_object_motion_m", minimum=0.0
    )
    gap_limit = _optional_gap_limit(max_sample_gap_s)
    t = _time_series(time_s)
    obj = _positions(object_position_m, t.size, "object_position_m")
    grip = _positions(gripper_position_m, t.size, "gripper_position_m")
    window = _window(t, start_time_s, end_time_s)
    if window is None:
        return _empty_result(
            ("window_duration", "relative_position", "object_moved"),
            (
                "window_samples",
                "window_duration_s",
                "relative_drift_m",
                "object_motion_m",
                "gripper_motion_m",
                "max_sample_gap_s",
            ),
            gap=gap_limit is not None,
        )
    tw, ow, gw = t[window], obj[window], grip[window]
    span = float(tw[-1] - tw[0])
    gap = float(np.max(np.diff(tw))) if tw.size >= 2 else 0.0
    relative = ow - gw
    drift = float(np.max(np.linalg.norm(relative - relative[0], axis=1)))
    object_motion = float(np.max(np.linalg.norm(ow - ow[0], axis=1)))
    gripper_motion = float(np.max(np.linalg.norm(gw - gw[0], axis=1)))
    conditions = {
        "window_duration": tw.size >= 2 and span >= duration_limit - EPS,
        "relative_position": drift <= drift_limit + EPS,
        "object_moved": object_motion >= motion_limit - EPS,
    }
    if gap_limit is not None:
        conditions["sample_gap"] = gap <= gap_limit + EPS
    values = {
        "window_samples": float(tw.size),
        "window_duration_s": span,
        "relative_drift_m": drift,
        "object_motion_m": object_motion,
        "gripper_motion_m": gripper_motion,
        "max_sample_gap_s": gap,
    }
    return _result(conditions, values)


def check_grasp_hold(
    episode_arrays: Mapping[str, Any],
    *,
    start_time_s: float | None = None,
    start_phase: str | None = None,
    end_time_s: float | None = None,
    object_field: str | None = None,
    gripper_field: str | None = None,
    min_duration_s: float = 0.0,
    max_relative_drift_m: float = GRASP_MAX_RELATIVE_DRIFT_M,
    min_object_motion_m: float = GRASP_MIN_OBJECT_MOTION_M,
    max_sample_gap_s: float | None = None,
) -> CheckResult:
    """Run :func:`hold_confirmed` on replayed episode arrays.

    Object pose comes from ``object_field`` or ``can_pose``/``object_pose``;
    gripper pose comes from ``gripper_field`` or
    ``tcp_pose``/``gripper_pose``/``eef_pose``. Pass exactly one of
    ``start_time_s`` or ``start_phase`` (the start of that phase).
    """
    if (start_time_s is None) == (start_phase is None):
        raise ValueError("pass exactly one of start_time_s or start_phase")
    try:
        t = episode_arrays["time_s"]
    except (KeyError, TypeError) as exc:
        raise ValueError("episode arrays must provide time_s") from exc
    n = np.asarray(t).size
    object_name = _field_name(
        episode_arrays, object_field, ("can_pose", "object_pose"), "object pose"
    )
    gripper_name = _field_name(
        episode_arrays,
        gripper_field,
        ("tcp_pose", "gripper_pose", "eef_pose"),
        "gripper pose",
    )
    obj = _positions(episode_arrays[object_name], n, object_name)
    grip = _positions(episode_arrays[gripper_name], n, gripper_name)
    start = (
        start_time_s
        if start_time_s is not None
        else phase_time(episode_arrays, start_phase, boundary="start")
    )
    return hold_confirmed(
        t,
        obj,
        grip,
        start_time_s=start,
        end_time_s=end_time_s,
        min_duration_s=min_duration_s,
        max_relative_drift_m=max_relative_drift_m,
        min_object_motion_m=min_object_motion_m,
        max_sample_gap_s=max_sample_gap_s,
    )


def _episode_forces(
    episode_arrays: Mapping[str, Any], forces_field: str
) -> tuple[Any, Any]:
    try:
        return episode_arrays["time_s"], episode_arrays[forces_field]
    except (KeyError, TypeError) as exc:
        raise ValueError(
            f"episode arrays must provide time_s and {forces_field!r}"
        ) from exc


def check_contact_hold(
    episode_arrays: Mapping[str, Any],
    *,
    forces_field: str,
    start_time_s: float | None = None,
    start_phase: str | None = None,
    end_time_s: float | None = None,
    min_force_n: float = GRASP_MIN_FORCE_N,
    min_duration_s: float = 0.0,
    max_sample_gap_s: float | None = None,
) -> CheckResult:
    """Run :func:`contact_hold_confirmed` on replayed episode arrays."""
    if (start_time_s is None) == (start_phase is None):
        raise ValueError("pass exactly one of start_time_s or start_phase")
    t, forces = _episode_forces(episode_arrays, forces_field)
    start = (
        start_time_s
        if start_time_s is not None
        else phase_time(episode_arrays, start_phase, boundary="start")
    )
    return contact_hold_confirmed(
        t,
        forces,
        start_time_s=start,
        end_time_s=end_time_s,
        min_force_n=min_force_n,
        min_duration_s=min_duration_s,
        max_sample_gap_s=max_sample_gap_s,
    )


def check_contact_released(
    episode_arrays: Mapping[str, Any],
    *,
    forces_field: str,
    start_time_s: float | None = None,
    start_phase: str | None = None,
    end_time_s: float | None = None,
    max_force_n: float = GRASP_MIN_FORCE_N,
    min_duration_s: float = 0.0,
    max_sample_gap_s: float | None = None,
) -> CheckResult:
    """Run :func:`contact_released` on replayed episode arrays."""
    if (start_time_s is None) == (start_phase is None):
        raise ValueError("pass exactly one of start_time_s or start_phase")
    t, forces = _episode_forces(episode_arrays, forces_field)
    start = (
        start_time_s
        if start_time_s is not None
        else phase_time(episode_arrays, start_phase, boundary="start")
    )
    return contact_released(
        t,
        forces,
        start_time_s=start,
        end_time_s=end_time_s,
        max_force_n=max_force_n,
        min_duration_s=min_duration_s,
        max_sample_gap_s=max_sample_gap_s,
    )


def handoff_confirmed(
    time_s: Sequence[float],
    object_position_m: Sequence[Sequence[float]],
    receiver_position_m: Sequence[Sequence[float]],
    *,
    start_time_s: float,
    end_time_s: float | None = None,
    sender_position_m: Sequence[Sequence[float]] | None = None,
    receiver_forces_n: Sequence[Sequence[float]] | None = None,
    sender_forces_n: Sequence[Sequence[float]] | None = None,
    min_duration_s: float = 0.0,
    max_relative_drift_m: float = GRASP_MAX_RELATIVE_DRIFT_M,
    min_object_motion_m: float = GRASP_MIN_OBJECT_MOTION_M,
    min_force_n: float = GRASP_MIN_FORCE_N,
    max_sample_gap_s: float | None = None,
) -> CheckResult:
    """Confirm a two-arm handoff: the receiver holds and the sender released.

    Receiver hold uses :func:`contact_hold_confirmed` when ``receiver_forces_n``
    is supplied, otherwise :func:`hold_confirmed` (object moves with the
    receiver at fixed relative offset). When ``sender_forces_n`` is supplied,
    :func:`contact_released` confirms the sender pads dropped to or below
    ``min_force_n``; otherwise, when ``sender_position_m`` is supplied, the
    object must separate from the sender (relative offset drift at least
    ``max_relative_drift_m``) while staying with the receiver.
    """
    if receiver_forces_n is not None:
        receiver = contact_hold_confirmed(
            time_s,
            receiver_forces_n,
            start_time_s=start_time_s,
            end_time_s=end_time_s,
            min_force_n=min_force_n,
            min_duration_s=min_duration_s,
            max_sample_gap_s=max_sample_gap_s,
        )
    else:
        receiver = hold_confirmed(
            time_s,
            object_position_m,
            receiver_position_m,
            start_time_s=start_time_s,
            end_time_s=end_time_s,
            min_duration_s=min_duration_s,
            max_relative_drift_m=max_relative_drift_m,
            min_object_motion_m=min_object_motion_m,
            max_sample_gap_s=max_sample_gap_s,
        )
    conditions = {"receiver_holds": receiver.passed}
    values = {f"receiver_{key}": value for key, value in receiver.values.items()}
    if sender_forces_n is not None:
        sender = contact_released(
            time_s,
            sender_forces_n,
            start_time_s=start_time_s,
            end_time_s=end_time_s,
            max_force_n=min_force_n,
            min_duration_s=min_duration_s,
            max_sample_gap_s=max_sample_gap_s,
        )
        conditions["sender_released"] = sender.passed
        values.update({f"sender_{key}": value for key, value in sender.values.items()})
    elif sender_position_m is not None:
        t = _time_series(time_s)
        obj = _positions(object_position_m, t.size, "object_position_m")
        sender_pos = _positions(sender_position_m, t.size, "sender_position_m")
        window = _window(t, start_time_s, end_time_s)
        if window is None:
            conditions["sender_released"] = False
            values["sender_relative_drift_m"] = 0.0
        else:
            relative = obj[window] - sender_pos[window]
            drift = float(np.max(np.linalg.norm(relative - relative[0], axis=1)))
            limit = _finite_number(
                max_relative_drift_m, "max_relative_drift_m", minimum=0.0
            )
            conditions["sender_released"] = drift >= limit + EPS
            values["sender_relative_drift_m"] = drift
    return _result(conditions, values)
