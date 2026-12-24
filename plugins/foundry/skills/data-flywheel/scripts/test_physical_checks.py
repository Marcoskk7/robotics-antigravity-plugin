"""Tests for the physical admission checks (synthetic trajectories)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from physical_checks import (
    GRASP_MAX_RELATIVE_DRIFT_M,
    SETTLE_MAX_DISPLACEMENT_M,
    SETTLE_MAX_SPEED_M_S,
    SETTLE_MIN_DURATION_S,
    CheckResult,
    check_contact_hold,
    check_contact_released,
    check_grasp_hold,
    check_release_settle,
    contact_hold_confirmed,
    contact_released,
    handoff_confirmed,
    hold_confirmed,
    phase_time,
    release_settle,
)

DT = 0.02


def grid(duration_s: float, dt: float = DT) -> np.ndarray:
    return np.arange(0.0, duration_s + dt / 2.0, dt)


def episode_arrays(
    *,
    phases: list[str],
    object_motion: np.ndarray | None = None,
    gripper_motion: np.ndarray | None = None,
    object_force: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Build a minimal replayed-episode array mapping (N actions, N+1 states)."""
    n = len(phases)
    time_s = np.arange(n + 1, dtype=float) * DT
    can_pose = np.zeros((n + 1, 7), dtype=float)
    can_pose[:, 3] = 1.0
    tcp_pose = np.zeros((n + 1, 7), dtype=float)
    tcp_pose[:, 3] = 1.0
    if object_motion is not None:
        can_pose[:, :3] = object_motion
    if gripper_motion is not None:
        tcp_pose[:, :3] = gripper_motion
    arrays = {
        "time_s": time_s,
        "can_pose": can_pose,
        "tcp_pose": tcp_pose,
        "phase_name": np.asarray(phases, dtype=object),
    }
    if object_force is not None:
        arrays["finger_normal_force_n"] = object_force
    return arrays


def test_release_settle_accepts_stationary_object():
    t = grid(3.0)
    position = np.tile([0.3, 0.1, 0.05], (t.size, 1))
    result = release_settle(t, position, release_time_s=0.5)
    assert isinstance(result, CheckResult)
    assert result.passed and result.reason == "ok"
    assert all(result.conditions.values())
    assert result.values["settle_duration_s"] >= SETTLE_MIN_DURATION_S
    assert result.values["max_speed_m_s"] == 0.0
    assert result.values["max_displacement_m"] == 0.0


def test_release_settle_rejects_drift_over_displacement_limit():
    t = grid(3.0)
    release = 0.5
    position = np.tile([0.3, 0.1, 0.05], (t.size, 1))
    late = t >= release - 1e-12
    fraction = (t[late] - release) / (t[-1] - release)
    position[late, 0] += 0.003 * fraction  # 3 mm over 2.5 s = 1.2 mm/s
    result = release_settle(t, position, release_time_s=release)
    assert not result.passed
    assert result.conditions["settle_duration"]
    assert result.conditions["settle_speed"]
    assert not result.conditions["settle_displacement"]
    assert "settle_displacement" in result.reason
    assert result.values["max_displacement_m"] > SETTLE_MAX_DISPLACEMENT_M


def test_release_settle_rejects_speed_while_displacement_stays_small():
    t = grid(3.0)
    release = 0.5
    position = np.zeros((t.size, 3))
    late = t >= release - 1e-12
    position[late, 0] = 0.0005 * np.sin(2.0 * np.pi * 4.0 * t[late])
    result = release_settle(t, position, release_time_s=release)
    assert not result.passed
    assert result.conditions["settle_duration"]
    assert not result.conditions["settle_speed"]
    assert result.conditions["settle_displacement"]
    assert result.values["max_speed_m_s"] > SETTLE_MAX_SPEED_M_S
    assert result.values["max_displacement_m"] <= SETTLE_MAX_DISPLACEMENT_M


def test_release_settle_requires_two_second_observation_window():
    t = grid(2.0)
    position = np.zeros((t.size, 3))
    result = release_settle(t, position, release_time_s=0.5)
    assert not result.passed
    assert not result.conditions["settle_duration"]
    assert result.conditions["settle_speed"]
    assert result.conditions["settle_displacement"]


def test_release_settle_checks_velocity_field_too():
    t = grid(3.0)
    position = np.zeros((t.size, 3))
    velocity = np.zeros((t.size, 6))
    velocity[:, 3:] = [0.003, 0.0, 0.0]
    result = release_settle(
        t, position, release_time_s=0.5, velocity_m_s=velocity
    )
    assert not result.passed
    assert not result.conditions["settle_speed"]
    assert result.conditions["settle_displacement"]


def test_release_settle_rejects_speed_exactly_at_limit():
    t = np.array([0.0, 0.5, 1.5, 2.5])
    position = np.zeros((t.size, 3))
    velocity = np.zeros((t.size, 6))
    velocity[:, 3] = SETTLE_MAX_SPEED_M_S  # exactly 2 mm/s
    result = release_settle(
        t, position, release_time_s=0.5, velocity_m_s=velocity
    )
    assert not result.passed
    assert result.conditions["settle_duration"]
    assert not result.conditions["settle_speed"]
    assert result.conditions["settle_displacement"]

    below = velocity.copy()
    below[:, 3] = SETTLE_MAX_SPEED_M_S * 0.999
    passed = release_settle(
        t, position, release_time_s=0.5, velocity_m_s=below
    )
    assert passed.passed
    assert passed.conditions["settle_speed"]

    # Position-derived speed exactly at the limit (0.001 m over 0.5 s).
    derived_t = np.array([0.0, 0.5, 1.0, 2.5])
    derived_position = np.zeros((derived_t.size, 3))
    derived_position[2:, 0] = 0.001
    derived = release_settle(
        derived_t, derived_position, release_time_s=0.5
    )
    assert not derived.passed
    assert not derived.conditions["settle_speed"]
    assert derived.conditions["settle_displacement"]


def test_release_settle_rejects_displacement_exactly_at_limit():
    t = np.array([0.0, 0.5, 1.5, 2.5])
    position = np.zeros((t.size, 3))
    position[2, 0] = SETTLE_MAX_DISPLACEMENT_M / 2.0
    position[3, 0] = SETTLE_MAX_DISPLACEMENT_M  # exactly 2 mm over 2 s
    result = release_settle(t, position, release_time_s=0.5)
    assert not result.passed
    assert result.conditions["settle_duration"]
    assert result.conditions["settle_speed"]
    assert not result.conditions["settle_displacement"]
    assert result.values["max_displacement_m"] == SETTLE_MAX_DISPLACEMENT_M

    below = position.copy()
    below[2, 0] = SETTLE_MAX_DISPLACEMENT_M * 0.499
    below[3, 0] = SETTLE_MAX_DISPLACEMENT_M * 0.999
    passed = release_settle(t, below, release_time_s=0.5)
    assert passed.passed
    assert passed.conditions["settle_displacement"]


def test_check_release_settle_uses_phase_boundary_and_pose_alias():
    phases = ["approach"] * 10 + ["release"] * 10 + ["settle"] * 230
    arrays = episode_arrays(phases=phases)
    # Release ends at state 20 (t = 0.4 s); the rest spans more than 2 s.
    assert phase_time(arrays, "release", boundary="end") == pytest.approx(0.4)
    assert phase_time(arrays, "settle", boundary="start") == pytest.approx(0.4)
    del arrays["can_pose"]
    pose = np.zeros((len(arrays["time_s"]), 7), dtype=float)
    pose[:, 2] = 0.05
    pose[:, 3] = 1.0
    arrays["object_pose"] = pose
    result = check_release_settle(arrays, release_phase="release")
    assert result.passed and result.reason == "ok"


def test_check_release_settle_rejects_release_without_settle_window():
    phases = ["release"] * 10 + ["done"] * 10
    arrays = episode_arrays(phases=phases)
    result = check_release_settle(arrays, release_phase="release")
    assert not result.passed
    assert not result.conditions["settle_duration"]


def test_contact_hold_requires_every_pad_group():
    t = grid(1.0)
    forces = np.tile([0.08, 0.06], (t.size, 1))
    forces[t < 0.2] = 0.0  # ignition before the grasp window is ignored
    good = contact_hold_confirmed(
        t, forces, start_time_s=0.2, min_duration_s=0.5
    )
    assert good.passed and good.conditions["pad_contact"]
    bad = forces.copy()
    bad[t >= 0.4, 1] = 0.0
    result = contact_hold_confirmed(
        t, bad, start_time_s=0.2, min_duration_s=0.5
    )
    assert not result.passed
    assert not result.conditions["pad_contact"]
    assert result.conditions["contact_duration"]


def test_contact_released_and_bounded_window():
    t = grid(1.0)
    forces = np.zeros((t.size, 2))
    forces[t >= 0.5] = 0.005
    result = contact_released(
        t, forces, start_time_s=0.4, min_duration_s=0.2
    )
    assert result.passed
    residual = forces.copy()
    residual[t >= 0.6, 0] = 0.03
    failed = contact_released(
        t, residual, start_time_s=0.4, min_duration_s=0.2
    )
    assert not failed.passed
    assert not failed.conditions["pads_released"]
    assert failed.values["max_abs_force_n"] == pytest.approx(0.03)


def test_hold_confirmed_accepts_object_following_gripper():
    t = grid(1.0)
    gripper = np.zeros((t.size, 3))
    gripper[:, 0] = 0.1 * t
    offset = np.array([0.02, 0.0, -0.03])
    result = hold_confirmed(
        t, gripper + offset, gripper, start_time_s=0.1, min_duration_s=0.4
    )
    assert result.passed and result.reason == "ok"
    assert result.values["gripper_motion_m"] > 0.0
    assert result.values["relative_drift_m"] < 1e-12


def test_hold_confirmed_rejects_empty_grasp_and_slip():
    t = grid(1.0)
    gripper = np.zeros((t.size, 3))
    gripper[:, 0] = 0.1 * t
    object_static = np.zeros((t.size, 3))
    empty = hold_confirmed(
        t, object_static, gripper, start_time_s=0.1, min_duration_s=0.4
    )
    assert not empty.passed
    assert not empty.conditions["relative_position"]
    assert not empty.conditions["object_moved"]
    assert "relative_position" in empty.reason
    assert "object_moved" in empty.reason

    offset = np.array([0.02, 0.0, -0.03])
    slip = np.zeros((t.size, 3))
    slip[:, 0] = np.linspace(0.0, 2.0 * GRASP_MAX_RELATIVE_DRIFT_M, t.size)
    slipping_object = gripper + offset + slip
    slip_result = hold_confirmed(
        t, slipping_object, gripper, start_time_s=0.1, min_duration_s=0.4
    )
    assert not slip_result.passed
    assert not slip_result.conditions["relative_position"]
    assert slip_result.conditions["object_moved"]
    assert slip_result.values["relative_drift_m"] > GRASP_MAX_RELATIVE_DRIFT_M


def test_check_grasp_hold_reads_episode_arrays_from_phase_start():
    phases = ["approach"] * 20 + ["lift"] * 80 + ["hold"] * 20
    n = len(phases)
    t = np.arange(n + 1, dtype=float) * DT
    motion = np.zeros((n + 1, 3))
    motion[:, 2] = np.clip((t - 20 * DT) * 0.05, 0.0, 0.04)
    offset = np.array([0.01, 0.0, 0.02])
    arrays = episode_arrays(
        phases=phases, object_motion=motion, gripper_motion=motion + offset
    )
    result = check_grasp_hold(arrays, start_phase="lift")
    assert result.passed, result.reason
    assert result.values["object_motion_m"] > 0.02

    empty = episode_arrays(
        phases=phases,
        object_motion=np.zeros_like(motion),
        gripper_motion=motion + offset,
    )
    failed = check_grasp_hold(empty, start_phase="lift")
    assert not failed.passed
    assert "relative_position" in failed.reason


def test_check_contact_wrappers_use_episode_fields_and_phase():
    phases = ["approach"] * 20 + ["lift"] * 80
    n = len(phases)
    t = np.arange(n + 1, dtype=float) * DT
    forces = np.tile([0.08, 0.07], (n + 1, 1))
    forces[t < 20 * DT] = 0.0
    arrays = episode_arrays(phases=phases, object_force=forces)
    held = check_contact_hold(
        arrays, forces_field="finger_normal_force_n", start_phase="lift"
    )
    assert held.passed
    released = check_contact_released(
        arrays, forces_field="finger_normal_force_n", start_phase="lift"
    )
    assert not released.passed
    assert not released.conditions["pads_released"]


def test_handoff_confirmed_accepts_receiver_hold_and_sender_release():
    t = grid(1.0)
    receiver_forces = np.tile([0.05, 0.06], (t.size, 1))
    sender_forces = np.tile([0.05, 0.05], (t.size, 1))
    sender_forces[t >= 0.2] = 0.0
    object_pos = np.zeros((t.size, 3))
    receiver_pos = np.zeros((t.size, 3))
    result = handoff_confirmed(
        t,
        object_pos,
        receiver_pos,
        start_time_s=0.2,
        receiver_forces_n=receiver_forces,
        sender_forces_n=sender_forces,
        min_duration_s=0.3,
    )
    assert result.passed and result.reason == "ok"
    assert result.conditions["receiver_holds"]
    assert result.conditions["sender_released"]


def test_handoff_confirmed_rejects_failed_handoff():
    t = grid(1.0)
    receiver_forces = np.zeros((t.size, 2))
    sender_forces = np.tile([0.05, 0.05], (t.size, 1))
    result = handoff_confirmed(
        t,
        np.zeros((t.size, 3)),
        np.zeros((t.size, 3)),
        start_time_s=0.2,
        receiver_forces_n=receiver_forces,
        sender_forces_n=sender_forces,
        min_duration_s=0.3,
    )
    assert not result.passed
    assert not result.conditions["receiver_holds"]
    assert not result.conditions["sender_released"]
    assert "receiver_holds" in result.reason
    assert "sender_released" in result.reason

    gripper = np.zeros((t.size, 3))
    gripper[:, 0] = 0.1 * t
    kinematic = handoff_confirmed(
        t,
        np.zeros((t.size, 3)),
        gripper,
        start_time_s=0.2,
        min_duration_s=0.3,
    )
    assert not kinematic.passed
    assert not kinematic.conditions["receiver_holds"]


def test_handoff_confirmed_kinematic_sender_separation():
    t = grid(1.0)
    receiver = np.zeros((t.size, 3))
    receiver[:, 0] = 0.1 * t
    object_pos = receiver + np.array([0.02, 0.0, 0.0])
    sender = object_pos.copy()
    sender[:, 0] -= 0.1 * (t - 0.2).clip(0.0, None)
    passed = handoff_confirmed(
        t,
        object_pos,
        receiver,
        start_time_s=0.2,
        sender_position_m=sender,
        min_duration_s=0.3,
    )
    assert passed.passed
    assert passed.conditions["receiver_holds"]
    assert passed.conditions["sender_released"]

    attached_sender = sender.copy()
    attached_sender[:, 0] = object_pos[:, 0] - 0.01
    attached = handoff_confirmed(
        t,
        object_pos,
        receiver,
        start_time_s=0.2,
        sender_position_m=attached_sender,
        min_duration_s=0.3,
    )
    assert attached.conditions["receiver_holds"]
    assert not attached.conditions["sender_released"]


def test_checks_do_not_mutate_inputs():
    t = grid(1.0)
    position = np.tile([0.3, 0.1, 0.05], (t.size, 1))
    gripper = np.zeros((t.size, 3))
    gripper[:, 0] = 0.1 * t
    forces = np.tile([0.05, 0.05], (t.size, 1))
    snapshots = [array.copy() for array in (t, position, gripper, forces)]
    release_settle(t, position, release_time_s=0.1)
    hold_confirmed(t, gripper + 0.01, gripper, start_time_s=0.1)
    contact_hold_confirmed(t, forces, start_time_s=0.1)
    contact_released(t, forces, start_time_s=0.1)
    for before, after in zip(snapshots, (t, position, gripper, forces)):
        np.testing.assert_array_equal(before, after)


@pytest.mark.parametrize(
    "call",
    [
        lambda t, x: release_settle(t[::-1], x, release_time_s=0.0),
        lambda t, x: release_settle(t, x[:, :2], release_time_s=0.0),
        lambda t, x: release_settle(t, x, release_time_s=0.0, max_speed_m_s=-1),
        lambda t, x: release_settle(t, x, release_time_s=0.0, min_duration_s=True),
        lambda t, x: hold_confirmed(
            t, x, x, start_time_s=10.0, end_time_s=1.0
        ),
        lambda t, x: contact_hold_confirmed(
            t, np.zeros((t.size, 2)), start_time_s=0.0, min_force_n=-0.1
        ),
    ],
)
def test_checks_reject_malformed_inputs(call):
    t = grid(0.5)
    x = np.zeros((t.size, 3))
    with pytest.raises(ValueError):
        call(t, x)


def test_episode_wrappers_reject_missing_fields_and_ambiguous_start():
    arrays = {"time_s": np.arange(11, dtype=float) * DT, "phase_name": ["a"] * 10}
    with pytest.raises(ValueError):
        check_release_settle(arrays, release_phase="a")
    with pytest.raises(ValueError):
        check_release_settle(arrays, release_phase="missing")
    with pytest.raises(ValueError):
        check_grasp_hold(arrays, start_phase="a")
    with pytest.raises(ValueError):
        check_grasp_hold(
            arrays, start_phase="a", start_time_s=0.0
        )
