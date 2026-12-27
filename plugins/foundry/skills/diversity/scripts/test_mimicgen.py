"""Tests for mimicgen motion-pattern diversity (pure functions, no MuJoCo)."""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import adatempo
import mimicgen

DT = 0.02
CAN_XY = np.array([0.29, 0.07])
TARGET_XY = np.array([0.30, -0.10])
CAN_HEIGHT = 0.122
GRASP_Z = CAN_HEIGHT * 0.65
INITIAL_TCP = np.array([0.20, 0.00, 0.18])
OPEN_CTRL, CLOSE_CTRL = 1.0, -1.0

ADATEMPO_CONFIG = {
    "phase_steps": {
        "approach": 100,
        "descend": 90,
        "close": 60,
        "lift": 90,
        "transfer": 120,
        "lower": 90,
        "release": 50,
        "retreat": 90,
        "settle": 50,
    },
    "free_phases": ["approach", "lift", "transfer", "retreat", "settle"],
    "contact_phases": ["descend", "close", "lower", "release"],
    "free_multiplier_range": [0.70, 1.40],
    "contact_multiplier_range": [0.85, 1.15],
    "min_steps": 20,
    "dwell": {"after": "close", "name": "grasp_hold", "max_steps": 25},
}
CONFIG = {
    "pregrasp_height_m": [0.06, 0.18],
    "approach_offset_xy_m": {"radius": [0.0, 0.03]},
    "lift_height_m": [0.06, 0.18],
    "transfer_height_m": [0.06, 0.18],
    "transfer_detour_xy_m": {"radius": [0.0, 0.08]},
    "waypoint_noise_sigma_m": 0.002,
    "noise_clip_m": 0.006,
}
PHASES = list(ADATEMPO_CONFIG["phase_steps"])


def nominal_schedule():
    high_z = GRASP_Z + 0.10
    above = np.r_[CAN_XY, high_z]
    grasp = np.r_[CAN_XY, GRASP_Z]
    transfer = np.r_[TARGET_XY, high_z]
    place = np.r_[TARGET_XY, GRASP_Z + 0.002]
    return [
        ("approach", 2.0, INITIAL_TCP.copy(), above, OPEN_CTRL, OPEN_CTRL),
        ("descend", 1.8, above, grasp, OPEN_CTRL, OPEN_CTRL),
        ("close", 1.2, grasp, grasp, OPEN_CTRL, CLOSE_CTRL),
        ("lift", 1.8, grasp, above, CLOSE_CTRL, CLOSE_CTRL),
        ("transfer", 2.4, above, transfer, CLOSE_CTRL, CLOSE_CTRL),
        ("lower", 1.8, transfer, place, CLOSE_CTRL, CLOSE_CTRL),
        ("release", 1.0, place, place, CLOSE_CTRL, OPEN_CTRL),
        ("retreat", 1.8, place, transfer, OPEN_CTRL, OPEN_CTRL),
        ("settle", 1.0, transfer, transfer, OPEN_CTRL, OPEN_CTRL),
    ]


def make_variant(
    *,
    pregrasp=0.10,
    approach=(0.0, 0.0),
    lift=0.10,
    transfer=0.10,
    detour=(0.0, 0.0),
    sigma=0.0,
    noise_seed=0,
):
    return {
        "kind": "mimicgen",
        "segments": {
            "grasp": {
                "pregrasp_height_m": pregrasp,
                "approach_offset_xy_m": list(approach),
            },
            "transport": {
                "lift_height_m": lift,
                "transfer_height_m": transfer,
                "transfer_detour_xy_m": list(detour),
            },
        },
        "noise": {"seed": noise_seed, "sigma_m": sigma},
    }


def total_steps(schedule, dt=DT):
    return sum(int(round(duration / dt)) for _, duration, *_ in schedule)


def assert_continuous(schedule, initial=None):
    if initial is not None:
        assert np.allclose(schedule[0][2], initial)
    for previous, item in zip(schedule, schedule[1:]):
        assert np.allclose(item[2], previous[3], atol=1e-12, rtol=0.0)


def item_by_name(schedule, name):
    matches = [item for item in schedule if item[0] == name]
    assert len(matches) == 1
    return matches[0]


def test_sample_is_deterministic_and_records_exact_keys():
    first = mimicgen.sample(11, 0, CONFIG)
    assert first == mimicgen.sample(11, 0, CONFIG)
    assert first != mimicgen.sample(12, 0, CONFIG)
    assert first != mimicgen.sample(11, 1, CONFIG)
    assert set(first) == {"kind", "segments", "noise"}
    assert first["kind"] == "mimicgen"
    assert set(first["segments"]) == {"grasp", "transport"}
    assert set(first["segments"]["grasp"]) == {"pregrasp_height_m", "approach_offset_xy_m"}
    assert set(first["segments"]["transport"]) == {
        "lift_height_m",
        "transfer_height_m",
        "transfer_detour_xy_m",
    }
    assert set(first["noise"]) == {"seed", "sigma_m", "clip_m"}
    assert isinstance(first["noise"]["seed"], int)
    assert first["noise"]["sigma_m"] == pytest.approx(0.002)
    assert first["noise"]["clip_m"] == pytest.approx(0.006)
    assert json.loads(json.dumps(first)) == first
    assert mimicgen.sample(11, 0, {}) == mimicgen.sample(11, 0, CONFIG)


def test_sample_ranges_and_variation():
    pregrasp_values, detour_norms, offset_norms = set(), set(), set()
    for seed in range(40):
        variant = mimicgen.sample(seed, 0, CONFIG)
        grasp = variant["segments"]["grasp"]
        transport = variant["segments"]["transport"]
        assert 0.06 <= grasp["pregrasp_height_m"] <= 0.18
        assert 0.06 <= transport["lift_height_m"] <= 0.18
        assert 0.06 <= transport["transfer_height_m"] <= 0.18
        offset_norm = float(np.linalg.norm(grasp["approach_offset_xy_m"]))
        detour_norm = float(np.linalg.norm(transport["transfer_detour_xy_m"]))
        assert 0.0 <= offset_norm <= 0.03 + 1e-12
        assert 0.0 <= detour_norm <= 0.08 + 1e-12
        pregrasp_values.add(round(grasp["pregrasp_height_m"], 9))
        detour_norms.add(round(detour_norm, 9))
        offset_norms.add(round(offset_norm, 9))
        assert len(grasp["approach_offset_xy_m"]) == 2
        assert len(transport["transfer_detour_xy_m"]) == 2
    assert len(pregrasp_values) > 1
    assert len(detour_norms) > 1
    assert len(offset_norms) > 1


def test_sample_rejects_bad_config():
    with pytest.raises(ValueError):
        mimicgen.sample(0, 0, {**CONFIG, "bogus": 1})
    with pytest.raises(ValueError):
        mimicgen.sample(0, 0, {**CONFIG, "pregrasp_height_m": [0.2, 0.1]})
    with pytest.raises(ValueError):
        mimicgen.sample(0, 0, {**CONFIG, "lift_height_m": [-0.1, 0.1]})
    with pytest.raises(ValueError):
        mimicgen.sample(0, 0, {**CONFIG, "waypoint_noise_sigma_m": -0.001})
    with pytest.raises(ValueError):
        mimicgen.sample(0, 0, {**CONFIG, "approach_offset_xy_m": {}})


def test_transform_with_nominal_parameters_matches_input():
    schedule = nominal_schedule()
    transformed = mimicgen.transform(
        schedule, make_variant(), control_dt=DT
    )
    assert len(transformed) == len(schedule)
    assert [item[0] for item in transformed] == PHASES
    assert total_steps(transformed) == 740
    assert_continuous(transformed, INITIAL_TCP)
    for original, new in zip(schedule, transformed):
        assert new[0] == original[0]
        assert new[1] == pytest.approx(original[1])
        assert np.allclose(new[2], original[2])
        assert np.allclose(new[3], original[3])
        assert new[4] == pytest.approx(original[4])
        assert new[5] == pytest.approx(original[5])


def test_transform_varied_geometry_is_anchor_relative_and_continuous():
    schedule = nominal_schedule()
    transformed = mimicgen.transform(
        schedule,
        make_variant(pregrasp=0.15, approach=(0.02, -0.01), lift=0.12, transfer=0.08),
        control_dt=DT,
    )
    assert [item[0] for item in transformed] == PHASES
    assert total_steps(transformed) == 740
    assert_continuous(transformed, INITIAL_TCP)
    grasp_anchor = np.r_[CAN_XY, GRASP_Z]
    place_anchor = np.r_[TARGET_XY, GRASP_Z + 0.002]
    pregrasp = np.r_[CAN_XY + np.array([0.02, -0.01]), GRASP_Z + 0.15]
    lift_end = np.r_[CAN_XY, GRASP_Z + 0.12]
    transfer_end = np.r_[TARGET_XY, GRASP_Z + 0.08]

    approach = item_by_name(transformed, "approach")
    descend = item_by_name(transformed, "descend")
    close = item_by_name(transformed, "close")
    lift = item_by_name(transformed, "lift")
    transfer = item_by_name(transformed, "transfer")
    lower = item_by_name(transformed, "lower")
    release = item_by_name(transformed, "release")
    retreat = item_by_name(transformed, "retreat")
    settle = item_by_name(transformed, "settle")

    assert np.allclose(approach[2], INITIAL_TCP)
    assert np.allclose(approach[3], pregrasp)
    assert np.allclose(descend[2], pregrasp)
    assert np.allclose(descend[3], grasp_anchor)
    assert np.allclose(close[2], grasp_anchor)
    assert np.allclose(close[3], grasp_anchor)
    assert np.allclose(lift[2], grasp_anchor)
    assert np.allclose(lift[3], lift_end)
    assert np.allclose(transfer[2], lift_end)
    assert np.allclose(transfer[3], transfer_end)
    assert np.allclose(lower[2], transfer_end)
    assert np.allclose(lower[3], place_anchor)
    assert np.allclose(release[2], place_anchor)
    assert np.allclose(release[3], place_anchor)
    assert np.allclose(retreat[2], place_anchor)
    assert np.allclose(retreat[3], transfer_end)
    assert np.allclose(settle[2], transfer_end)
    assert np.allclose(settle[3], transfer_end)
    for original in schedule:
        new = item_by_name(transformed, original[0])
        assert new[1] == pytest.approx(original[1])
        assert (new[4], new[5]) == pytest.approx((original[4], original[5]))


def test_transform_transfer_detour_splits_into_two_items():
    schedule = nominal_schedule()
    transformed = mimicgen.transform(
        schedule,
        make_variant(lift=0.12, transfer=0.08, detour=(0.04, 0.03)),
        control_dt=DT,
    )
    names = [item[0] for item in transformed]
    assert names == [
        "approach",
        "descend",
        "close",
        "lift",
        "transfer",
        "transfer",
        "lower",
        "release",
        "retreat",
        "settle",
    ]
    assert total_steps(transformed) == 740
    assert_continuous(transformed, INITIAL_TCP)
    lift_end = np.r_[CAN_XY, GRASP_Z + 0.12]
    transfer_end = np.r_[TARGET_XY, GRASP_Z + 0.08]
    midpoint = 0.5 * (lift_end + transfer_end) + np.array([0.04, 0.03, 0.0])
    first, second = transformed[4], transformed[5]
    assert np.allclose(first[2], lift_end)
    assert np.allclose(first[3], midpoint)
    assert np.allclose(second[2], midpoint)
    assert np.allclose(second[3], transfer_end)
    assert first[1] == pytest.approx(1.2)
    assert second[1] == pytest.approx(1.2)
    assert (first[4], first[5]) == pytest.approx((CLOSE_CTRL, CLOSE_CTRL))
    assert (second[4], second[5]) == pytest.approx((CLOSE_CTRL, CLOSE_CTRL))
    retreat = item_by_name(transformed, "retreat")
    settle = item_by_name(transformed, "settle")
    assert np.allclose(retreat[3], transfer_end)
    assert np.allclose(settle[2], transfer_end)
    assert np.allclose(settle[3], transfer_end)


def test_transform_zero_detour_does_not_split():
    schedule = nominal_schedule()
    transformed = mimicgen.transform(
        schedule, make_variant(detour=(0.0, 0.0)), control_dt=DT
    )
    assert [item[0] for item in transformed] == PHASES
    assert total_steps(transformed) == 740


def test_transform_noise_keeps_contact_points_and_is_deterministic():
    schedule = nominal_schedule()
    clean = mimicgen.transform(
        schedule,
        make_variant(pregrasp=0.13, approach=(0.01, 0.02), lift=0.14, transfer=0.09, detour=(0.03, 0.0)),
        control_dt=DT,
    )
    noisy_variant = make_variant(
        pregrasp=0.13,
        approach=(0.01, 0.02),
        lift=0.14,
        transfer=0.09,
        detour=(0.03, 0.0),
        sigma=0.002,
        noise_seed=77,
    )
    noisy = mimicgen.transform(schedule, noisy_variant, control_dt=DT)
    again = mimicgen.transform(schedule, noisy_variant, control_dt=DT)
    assert all(np.allclose(a[2], b[2]) and np.allclose(a[3], b[3]) for a, b in zip(noisy, again))
    assert total_steps(noisy) == 740
    assert [item[0] for item in noisy] == [item[0] for item in clean]
    assert_continuous(noisy, INITIAL_TCP)

    grasp_anchor = np.r_[CAN_XY, GRASP_Z]
    place_anchor = np.r_[TARGET_XY, GRASP_Z + 0.002]
    assert np.allclose(item_by_name(noisy, "descend")[3], grasp_anchor)
    assert np.allclose(item_by_name(noisy, "close")[2], grasp_anchor)
    assert np.allclose(item_by_name(noisy, "lift")[2], grasp_anchor)
    assert np.allclose(item_by_name(noisy, "lower")[3], place_anchor)
    assert np.allclose(item_by_name(noisy, "release")[3], place_anchor)
    assert np.allclose(item_by_name(noisy, "retreat")[2], place_anchor)
    assert np.allclose(noisy[0][2], INITIAL_TCP)

    changed = False
    for clean_item, noisy_item in zip(clean, noisy):
        assert clean_item[1] == pytest.approx(noisy_item[1])
        assert (clean_item[4], clean_item[5]) == pytest.approx((noisy_item[4], noisy_item[5]))
        for field in (2, 3):
            delta = noisy_item[field] - clean_item[field]
            if np.any(np.abs(delta) > 0):
                changed = True
            assert np.all(np.abs(delta) <= 0.006 + 1e-12)
    assert changed
    different_seed = mimicgen.transform(
        schedule, {**noisy_variant, "noise": {"seed": 78, "sigma_m": 0.002}}, control_dt=DT
    )
    assert any(
        not np.allclose(a[3], b[3]) for a, b in zip(noisy, different_seed)
    )


def test_transform_noise_clip_is_enforced():
    schedule = nominal_schedule()
    clean = mimicgen.transform(schedule, make_variant(pregrasp=0.13, lift=0.14), control_dt=DT)
    variant = make_variant(pregrasp=0.13, lift=0.14, sigma=0.5, noise_seed=4)
    variant["noise"]["clip_m"] = 0.006
    noisy = mimicgen.transform(schedule, variant, control_dt=DT)
    for clean_item, noisy_item in zip(clean, noisy):
        for field in (2, 3):
            delta = noisy_item[field] - clean_item[field]
            assert np.all(np.abs(delta) <= 0.006 + 1e-12)
    assert any(np.abs(noisy[0][3] - clean[0][3]) > 0)


def test_transform_combined_with_adatempo_keeps_steps_and_continuity():
    schedule = nominal_schedule()
    motion = mimicgen.sample(9, 0, {**CONFIG, "transfer_detour_xy_m": {"radius": [0.02, 0.08]}})
    transformed = mimicgen.transform(schedule, motion, control_dt=DT)
    assert [item[0] for item in transformed].count("transfer") == 2
    for seed in range(10):
        tempo = adatempo.sample(seed, 0, ADATEMPO_CONFIG)
        retimed = adatempo.retime(transformed, tempo, control_dt=DT)
        assert total_steps(retimed) == 740
        assert_continuous(retimed, INITIAL_TCP)
        names = [item[0] for item in retimed]
        dwell = tempo["dwell_steps"]
        phase_items = retimed
        if dwell > 0:
            index = names.index("grasp_hold")
            assert names[index - 1] == "close"
            assert dwell == int(round(retimed[index][1] / DT))
            assert retimed[index][4] == retimed[index][5]
            phase_items = retimed[:index] + retimed[index + 1 :]
        grouped_steps = {}
        for item in phase_items:
            grouped_steps[item[0]] = grouped_steps.get(item[0], 0) + int(round(item[1] / DT))
        assert grouped_steps == tempo["phase_steps"]
        grasp_anchor = np.r_[CAN_XY, GRASP_Z]
        place_anchor = np.r_[TARGET_XY, GRASP_Z + 0.002]
        assert np.allclose(item_by_name(phase_items, "descend")[3], grasp_anchor)
        assert np.allclose(item_by_name(phase_items, "lower")[3], place_anchor)


def test_transform_rejects_invalid_inputs():
    schedule = nominal_schedule()
    with pytest.raises(ValueError):
        mimicgen.transform(schedule, {"kind": "adatempo"}, control_dt=DT)
    with pytest.raises(ValueError):
        mimicgen.transform(schedule, make_variant(), control_dt=0.0)
    broken = copy.deepcopy(schedule)
    broken[0] = (broken[0][0], broken[0][1], broken[0][2], broken[0][3] + 0.01, broken[0][4], broken[0][5])
    with pytest.raises(ValueError):
        mimicgen.transform(broken, make_variant(), control_dt=DT)
    missing_phase = schedule[:-1]
    with pytest.raises(ValueError):
        mimicgen.transform(missing_phase, make_variant(), control_dt=DT)
    variant = make_variant()
    del variant["segments"]["grasp"]["pregrasp_height_m"]
    with pytest.raises(ValueError):
        mimicgen.transform(schedule, variant, control_dt=DT)
    bad_seed = make_variant(sigma=0.001)
    bad_seed["noise"]["seed"] = "abc"
    with pytest.raises(ValueError):
        mimicgen.transform(schedule, bad_seed, control_dt=DT)
    not_holding = copy.deepcopy(schedule)
    close = not_holding[2]
    not_holding[2] = (close[0], close[1], close[2], close[3] + 0.01, close[4], close[5])
    with pytest.raises(ValueError):
        mimicgen.transform(not_holding, make_variant(), control_dt=DT)
