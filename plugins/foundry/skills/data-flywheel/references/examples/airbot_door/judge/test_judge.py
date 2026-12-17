"""自包含的门开启判定器测试；不依赖采集数据。"""

from pathlib import Path

import numpy as np
import pytest

from judge import (
    ANGULAR_SPEED_RAD_S,
    INITIAL_CLOSED_TOL_RAD,
    OPEN_ANGLE_RAD,
    RELEASE_FORCE_N,
    judge,
)


ROOT = Path(__file__).resolve().parent
REQUIRED_ARRAYS = (
    "time_s",
    "door_angle_rad",
    "door_angular_velocity_rad_s",
    "contact_offsets",
    "contact_pairs",
    "contact_distances_m",
    "contact_forces",
)


def episode(target=0.35, initial=0.0, hold=None):
    """2 秒轨迹：0.2..1.1 s 开门，之后保持目标角度。"""
    t = np.arange(101) * 0.02
    angle = np.full(len(t), float(initial))
    ramp = np.clip((t - 0.2) / 0.9, 0.0, 1.0)
    angle[ramp > 0] = initial + (target - initial) * ramp[ramp > 0]
    if hold is not None:
        angle[t >= 1.1] = hold
    velocity = np.zeros(len(t))
    return dict(
        time_s=t,
        door_angle_rad=angle,
        door_angular_velocity_rad_s=velocity,
        contact_offsets=np.zeros(len(t) + 1, dtype=int),
        contact_pairs=np.empty((0, 2), dtype=int),
        contact_distances_m=np.empty(0),
        contact_forces=np.empty((0, 6)),
    ), scene()


def scene():
    return dict(robot_geom_ids={11, 12, 13}, door_geom_ids={41, 42, 43, 44, 45})


def simple_contacts(arrays, frames, pair, distance=-0.001, force=0.10):
    frames = np.atleast_1d(frames).astype(int)
    counts = np.zeros(len(arrays["time_s"]), dtype=int)
    counts[frames] = 1
    n = int(counts.sum())
    arrays["contact_offsets"] = np.r_[0, np.cumsum(counts)]
    arrays["contact_pairs"] = np.tile(np.asarray(pair, dtype=int), (n, 1))
    arrays["contact_distances_m"] = np.full(n, distance)
    arrays["contact_forces"] = np.zeros((n, 6))
    arrays["contact_forces"][:, 0] = force


SUCCESS_CASES = [
    ("nominal", {}),
    ("exact_open_angle", {"target": OPEN_ANGLE_RAD}),
    ("initial_closed_boundary", {"initial": INITIAL_CLOSED_TOL_RAD}),
    ("positive_distance_light_touch", {
        "nose": (("tail", (11, 41), 0.001, 0.10),)
    }),
    ("zero_distance_force_at_limit", {
        "nose": (("tail", (11, 41), 0.0, RELEASE_FORCE_N),)
    }),
]


def make_episode(name, kwargs):
    if "nose" in kwargs:
        arrays, sc = episode(**{k: v for k, v in kwargs.items() if k != "nose"})
        for spec_name, pair, distance, force in kwargs["nose"]:
            frames = np.flatnonzero(arrays["time_s"] >= 1.5)
            simple_contacts(arrays, frames, pair, distance=distance, force=force)
        return arrays, sc
    return episode(**kwargs)


@pytest.mark.parametrize("name,kwargs", SUCCESS_CASES, ids=[c[0] for c in SUCCESS_CASES])
def test_constructed_success(name, kwargs):
    verdict = judge(*make_episode(name, kwargs))
    assert verdict.success, (name, verdict)
    assert all(verdict.conditions.values())


def failure_case(name):
    if name == "initially_open":
        return episode(target=0.35, initial=0.02)
    if name == "never_opens":
        return episode(target=0.0)
    if name == "partial_open":
        return episode(target=0.20)
    if name == "closes_again":
        return episode(target=0.40, hold=0.20)
    if name == "swings_in_tail":
        arrays, sc = episode()
        arrays["door_angular_velocity_rad_s"][50:] = 0.06
        return arrays, sc
    if name == "angle_step_zero_velocity":
        arrays, sc = episode()
        arrays["door_angle_rad"][-2] += 0.005
        return arrays, sc
    if name == "holding_handle":
        arrays, sc = episode()
        frames = np.flatnonzero(arrays["time_s"] >= 1.5)
        simple_contacts(arrays, frames, (12, 45))
        return arrays, sc
    if name == "penultimate_contact":
        arrays, sc = episode()
        simple_contacts(arrays, [-2], (45, 12))
        return arrays, sc
    if name == "short_recording":
        arrays, sc = episode(target=0.35)
        cut = 16
        for key in ("time_s", "door_angle_rad", "door_angular_velocity_rad_s"):
            arrays[key] = arrays[key][:cut]
        arrays["contact_offsets"] = arrays["contact_offsets"][:cut + 1]
        return arrays, sc
    if name == "sampling_hole":
        arrays, sc = episode()
        arrays["time_s"][20:] += 0.20
        return arrays, sc
    raise ValueError(name)


FAILURE_CASES = [
    ("initially_open", "initial_closed"),
    ("never_opens", "opened"),
    ("partial_open", "opened"),
    ("closes_again", "held_open"),
    ("swings_in_tail", "angular_still"),
    ("angle_step_zero_velocity", "angular_still"),
    ("holding_handle", "released"),
    ("penultimate_contact", "released"),
    ("short_recording", "observed_window"),
    ("sampling_hole", "observed_window"),
]


@pytest.mark.parametrize("name,condition", FAILURE_CASES, ids=[c[0] for c in FAILURE_CASES])
def test_constructed_failure(name, condition):
    verdict = judge(*failure_case(name))
    assert not verdict.success, (name, verdict)
    assert not verdict.conditions[condition], (name, verdict)


@pytest.mark.parametrize("distance,force,released", [
    (0.001, 0.0, True),
    (0.001, 0.10, True),
    (np.nextafter(0.0, 1.0), 0.10, True),
    (-0.001, 0.0, True),
    (-0.001, RELEASE_FORCE_N, True),
    (-0.001, -RELEASE_FORCE_N, True),
    (-0.001, np.nextafter(RELEASE_FORCE_N, np.inf), False),
    (0.0, RELEASE_FORCE_N, True),
    (0.0, np.nextafter(RELEASE_FORCE_N, np.inf), False),
], ids=["margin_zero_force", "margin_force", "positive_distance_boundary", "touch_zero_force",
        "exact_limit", "negative_limit", "just_above_limit", "zero_distance_limit",
        "zero_distance_above_limit"])
def test_released_contact_thresholds(distance, force, released):
    arrays, sc = episode()
    frames = np.flatnonzero(arrays["time_s"] >= 1.5)
    simple_contacts(arrays, frames, (42, 11), distance=distance, force=force)
    arrays["contact_forces"][:, 1:] = 100.0
    verdict = judge(arrays, sc)
    assert verdict.success is released
    assert verdict.conditions["released"] is released
    assert all(value for key, value in verdict.conditions.items() if key != "released")


def test_angular_speed_threshold():
    arrays, sc = episode()
    arrays["door_angular_velocity_rad_s"][-1] = ANGULAR_SPEED_RAD_S
    assert judge(arrays, sc).success
    arrays["door_angular_velocity_rad_s"][-1] = ANGULAR_SPEED_RAD_S + 1e-6
    verdict = judge(arrays, sc)
    assert not verdict.conditions["angular_still"]
    assert not verdict.success


def test_open_angle_boundary():
    arrays, sc = episode(target=OPEN_ANGLE_RAD - 1e-6)
    verdict = judge(arrays, sc)
    assert not verdict.conditions["opened"]
    assert not verdict.conditions["held_open"]
    assert not verdict.success


def test_inputs_not_mutated():
    arrays, sc = episode()
    frames = np.flatnonzero(arrays["time_s"] >= 1.5)
    simple_contacts(arrays, frames, (11, 41), distance=0.001, force=0.0)
    before = {key: arrays[key].copy() for key in REQUIRED_ARRAYS}
    scene_before = {key: set(value) for key, value in sc.items()}
    verdict = judge(arrays, sc)
    assert verdict.success
    for key in REQUIRED_ARRAYS:
        assert np.array_equal(arrays[key], before[key]), key
    assert {key: set(value) for key, value in sc.items()} == scene_before


def test_malformed_inputs_raise():
    arrays, sc = episode()
    cases = []
    for key in REQUIRED_ARRAYS:
        bad = dict(arrays)
        bad.pop(key)
        cases.append((bad, sc))
    bad = dict(arrays)
    bad["time_s"] = arrays["time_s"][::-1]
    cases.append((bad, sc))
    bad = dict(arrays)
    bad["door_angle_rad"] = np.where(
        np.arange(len(arrays["time_s"])) == 3, np.nan, arrays["door_angle_rad"]
    )
    cases.append((bad, sc))
    bad = dict(arrays)
    bad["contact_offsets"] = np.zeros(len(arrays["time_s"]), dtype=int)
    cases.append((bad, sc))
    bad = dict(arrays)
    bad["contact_offsets"] = arrays["contact_offsets"].astype(float)
    cases.append((bad, sc))
    bad = dict(arrays)
    bad["contact_pairs"] = np.empty((0, 3), dtype=int)
    cases.append((bad, sc))
    bad_scene = dict(sc, robot_geom_ids={45, 46})
    cases.append((arrays, bad_scene))
    cases.append((arrays, dict(sc, door_geom_ids=set())))
    cases.append((arrays, dict(robot_geom_ids={11, 12, 13})))
    for broken_arrays, broken_scene in cases:
        with pytest.raises(ValueError):
            judge(broken_arrays, broken_scene)
