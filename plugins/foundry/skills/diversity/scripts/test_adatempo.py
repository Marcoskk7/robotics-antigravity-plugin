"""Tests for adatempo rhythm diversity (pure functions, no MuJoCo)."""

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

DT = 0.02
NOMINAL_STEPS = {
    "approach": 100,
    "descend": 90,
    "close": 60,
    "lift": 90,
    "transfer": 120,
    "lower": 90,
    "release": 50,
    "retreat": 90,
    "settle": 50,
}
FREE = ["approach", "lift", "transfer", "retreat", "settle"]
CONTACT = ["descend", "close", "lower", "release"]
CONFIG = {
    "phase_steps": dict(NOMINAL_STEPS),
    "free_phases": list(FREE),
    "contact_phases": list(CONTACT),
    "free_multiplier_range": [0.70, 1.40],
    "contact_multiplier_range": [0.85, 1.15],
    "min_steps": 20,
    "dwell": {"after": "close", "name": "grasp_hold", "max_steps": 25},
}


def config(**overrides):
    merged = copy.deepcopy(CONFIG)
    merged.update(overrides)
    return merged


def nominal_schedule():
    open_ctrl, close_ctrl = 1.0, -1.0
    can_xy = np.array([0.25, 0.33])
    target_xy = np.array([0.27, 0.35])
    grasp_z = 0.0793
    high_z = grasp_z + 0.10
    above = np.r_[can_xy, high_z]
    grasp = np.r_[can_xy, grasp_z]
    transfer = np.r_[target_xy, high_z]
    place = np.r_[target_xy, grasp_z + 0.002]
    initial = np.array([0.20, 0.10, 0.30])
    return [
        ("approach", 2.0, initial, above, open_ctrl, open_ctrl),
        ("descend", 1.8, above, grasp, open_ctrl, open_ctrl),
        ("close", 1.2, grasp, grasp, open_ctrl, close_ctrl),
        ("lift", 1.8, grasp, above, close_ctrl, close_ctrl),
        ("transfer", 2.4, above, transfer, close_ctrl, close_ctrl),
        ("lower", 1.8, transfer, place, close_ctrl, close_ctrl),
        ("release", 1.0, place, place, close_ctrl, open_ctrl),
        ("retreat", 1.8, place, transfer, open_ctrl, open_ctrl),
        ("settle", 1.0, transfer, transfer, open_ctrl, open_ctrl),
    ]


def total_steps(schedule, dt=DT):
    return sum(int(round(duration / dt)) for _, duration, *_ in schedule)


def manual_variant(phase_steps=None, *, dwell_steps=0, dwell=None, phase_order=None):
    steps = dict(NOMINAL_STEPS if phase_steps is None else phase_steps)
    order = list(NOMINAL_STEPS if phase_order is None else phase_order)
    return {
        "kind": "adatempo",
        "phase_steps": steps,
        "phase_speed": {name: steps[name] / NOMINAL_STEPS.get(name, steps[name]) for name in order},
        "phase_order": order,
        "dwell_steps": dwell_steps,
        "dwell": dwell,
    }


def test_sample_is_deterministic_and_varies():
    first = adatempo.sample(17, 0, CONFIG)
    assert first == adatempo.sample(17, 0, CONFIG)
    assert first != adatempo.sample(18, 0, CONFIG)
    assert first != adatempo.sample(17, 1, CONFIG)
    assert set(first) == {
        "kind",
        "phase_steps",
        "phase_speed",
        "phase_order",
        "dwell_steps",
        "dwell",
    }
    assert first["kind"] == "adatempo"
    assert first["phase_order"] == list(NOMINAL_STEPS)
    assert first["dwell"] == CONFIG["dwell"]
    assert json.loads(json.dumps(first)) == first


def test_sample_respects_budget_bounds_and_speed():
    for seed in range(30):
        variant = adatempo.sample(seed, 0, CONFIG)
        steps = variant["phase_steps"]
        dwell = variant["dwell_steps"]
        assert 0 <= dwell <= 25
        assert all(isinstance(value, int) for value in steps.values())
        assert all(value >= CONFIG["min_steps"] for value in steps.values())
        assert sum(steps.values()) + dwell == 740
        for name, value in steps.items():
            assert variant["phase_speed"][name] == pytest.approx(value / NOMINAL_STEPS[name])


def test_sample_dwell_disabled():
    variant = adatempo.sample(5, 0, config(dwell=None))
    assert variant["dwell"] is None
    assert variant["dwell_steps"] == 0
    assert sum(variant["phase_steps"].values()) == 740


def test_sample_constant_multipliers_reproduce_nominal():
    variant = adatempo.sample(
        0,
        0,
        config(
            free_multiplier_range=[1.0, 1.0],
            contact_multiplier_range=[1.0, 1.0],
            dwell=None,
        ),
    )
    assert variant["phase_steps"] == NOMINAL_STEPS
    assert variant["dwell_steps"] == 0


def test_sample_min_steps_clamps_small_phases():
    cfg = config(
        free_multiplier_range=[1.0, 1.0],
        contact_multiplier_range=[1.0, 1.0],
        min_steps=60,
        dwell=None,
    )
    variant = adatempo.sample(3, 0, cfg)
    assert all(value >= 60 for value in variant["phase_steps"].values())
    assert sum(variant["phase_steps"].values()) == 740
    assert variant["phase_steps"]["release"] == 60
    assert variant["phase_steps"]["settle"] == 60


def test_sample_extreme_multipliers_keep_total():
    cfg = config(
        free_multiplier_range=[0.01, 0.01],
        contact_multiplier_range=[5.0, 5.0],
        min_steps=20,
    )
    variant = adatempo.sample(1, 0, cfg)
    steps = variant["phase_steps"]
    assert all(value >= 20 for value in steps.values())
    assert sum(steps.values()) + variant["dwell_steps"] == 740


def test_sample_rejects_bad_config():
    with pytest.raises(ValueError):
        adatempo.sample(0, 0, {**CONFIG, "bogus": 1})
    missing = copy.deepcopy(CONFIG)
    del missing["phase_steps"]
    with pytest.raises(ValueError):
        adatempo.sample(0, 0, missing)
    with pytest.raises(ValueError):
        adatempo.sample(0, 0, config(contact_phases=CONTACT[:-1]))
    with pytest.raises(ValueError):
        adatempo.sample(0, 0, config(free_phases=FREE + ["close"]))
    with pytest.raises(ValueError):
        adatempo.sample(0, 0, config(free_multiplier_range=[1.4, 0.7]))
    with pytest.raises(ValueError):
        adatempo.sample(0, 0, config(dwell={"after": "missing", "name": "d", "max_steps": 5}))
    with pytest.raises(ValueError):
        adatempo.sample(0, 0, config(min_steps=100))


def test_retime_nominal_variant_matches_baseline():
    schedule = nominal_schedule()
    variant = manual_variant()
    retimed = adatempo.retime(schedule, variant, control_dt=DT)
    assert len(retimed) == len(schedule)
    assert total_steps(retimed) == 740
    for (name, duration, start, end, g0, g1), (r_name, r_dur, r_start, r_end, r_g0, r_g1) in zip(
        schedule, retimed
    ):
        assert r_name == name
        assert r_dur == pytest.approx(duration)
        assert np.array_equal(r_start, start)
        assert np.array_equal(r_end, end)
        assert (r_g0, r_g1) == pytest.approx((g0, g1))


def test_retime_sampled_variants_preserve_total_and_dwell():
    schedule = nominal_schedule()
    saw_zero, saw_positive = False, False
    for seed in range(25):
        variant = adatempo.sample(seed, 0, CONFIG)
        retimed = adatempo.retime(schedule, variant, control_dt=DT)
        assert total_steps(retimed) == 740
        dwell = variant["dwell_steps"]
        if dwell > 0:
            saw_positive = True
            names = [item[0] for item in retimed]
            assert names.count("grasp_hold") == 1
            index = names.index("grasp_hold")
            assert names[index - 1] == "close"
            previous = retimed[index - 1]
            inserted = retimed[index]
            assert inserted[1] == pytest.approx(dwell * DT)
            assert np.array_equal(inserted[2], previous[3])
            assert np.array_equal(inserted[3], previous[3])
            assert inserted[4] == previous[5]
            assert inserted[5] == previous[5]
            phase_items = retimed[:index] + retimed[index + 1 :]
        else:
            saw_zero = True
            phase_items = retimed
            assert "grasp_hold" not in [item[0] for item in retimed]
        assert [item[0] for item in phase_items] == list(NOMINAL_STEPS)
        for item, name in zip(phase_items, NOMINAL_STEPS):
            assert int(round(item[1] / DT)) == variant["phase_steps"][name]
    assert saw_zero and saw_positive
    for previous, item in zip(retimed, retimed[1:]):
        assert np.allclose(item[2], previous[3])


def test_retime_splits_steps_across_consecutive_same_name_items():
    schedule = nominal_schedule()
    split = []
    for item in schedule:
        name, duration, start, end, g0, g1 = item
        if name == "transfer":
            middle = 0.5 * (start + end)
            split.append(("transfer", 1.2, start, middle, g0, g1))
            split.append(("transfer", 1.2, middle, end, g0, g1))
        else:
            split.append(item)
    steps = dict(NOMINAL_STEPS)
    steps["transfer"] = 133
    steps["settle"] = 37
    variant = manual_variant(steps)
    retimed = adatempo.retime(split, variant, control_dt=DT)
    transfers = [item for item in retimed if item[0] == "transfer"]
    assert len(transfers) == 2
    counts = [int(round(item[1] / DT)) for item in transfers]
    assert counts == [67, 66]
    assert sum(counts) == 133
    assert np.array_equal(transfers[0][2], split[4][2])
    assert np.array_equal(transfers[0][3], split[5][2])
    assert np.array_equal(transfers[1][2], split[5][2])
    assert np.array_equal(transfers[1][3], split[5][3])
    assert total_steps(retimed) == 740
    settle = next(item for item in retimed if item[0] == "settle")
    assert int(round(settle[1] / DT)) == 37
    for previous, item in zip(retimed, retimed[1:]):
        assert np.allclose(item[2], previous[3])


def test_retime_on_split_schedule_with_dwell():
    schedule = nominal_schedule()
    split = []
    for item in schedule:
        name, duration, start, end, g0, g1 = item
        if name == "transfer":
            middle = 0.5 * (start + end)
            split.append(("transfer", 1.2, start, middle, g0, g1))
            split.append(("transfer", 1.2, middle, end, g0, g1))
        else:
            split.append(item)
    variant = adatempo.sample(4, 0, CONFIG)
    retimed = adatempo.retime(split, variant, control_dt=DT)
    assert total_steps(retimed) == 740
    transfers = [item for item in retimed if item[0] == "transfer"]
    assert len(transfers) == 2
    assert sum(int(round(item[1] / DT)) for item in transfers) == variant["phase_steps"]["transfer"]


def test_retime_rejects_invalid_inputs():
    schedule = nominal_schedule()
    with pytest.raises(ValueError):
        adatempo.retime(schedule, {"kind": "mimicgen"}, control_dt=DT)
    with pytest.raises(ValueError):
        adatempo.retime(schedule, manual_variant(), control_dt=0.0)
    with pytest.raises(ValueError):
        adatempo.retime(schedule, manual_variant(), control_dt=float("nan"))
    wrong = manual_variant()
    wrong["phase_steps"]["extra"] = 0
    with pytest.raises(ValueError):
        adatempo.retime(schedule, wrong, control_dt=DT)
    no_phase = nominal_schedule()[:-1]
    with pytest.raises(ValueError):
        adatempo.retime(no_phase, manual_variant(), control_dt=DT)
    reordered = schedule[1:] + schedule[:1]
    with pytest.raises(ValueError):
        adatempo.retime(reordered, manual_variant(), control_dt=DT)
    with pytest.raises(ValueError):
        adatempo.retime(
            schedule,
            manual_variant(dwell_steps=5, dwell=None),
            control_dt=DT,
        )
    with pytest.raises(ValueError):
        adatempo.retime(
            schedule,
            manual_variant(
                dwell_steps=5,
                dwell={"after": "missing", "name": "hold", "max_steps": 10},
            ),
            control_dt=DT,
        )
    too_many = manual_variant({**NOMINAL_STEPS, "transfer": 133})
    with pytest.raises(ValueError):
        adatempo.retime(schedule, too_many, control_dt=DT)


def test_relative_tempo_and_consensus():
    tempo = adatempo.relative_tempo(NOMINAL_STEPS)
    assert sum(tempo.values()) == pytest.approx(1.0)
    assert tempo["transfer"] == pytest.approx(120 / 740)
    with pytest.raises(ValueError):
        adatempo.relative_tempo({})
    with pytest.raises(ValueError):
        adatempo.relative_tempo({"a": 0, "b": 0})
    result = adatempo.consensus(
        [{"a": 0.5, "b": 0.5}, {"a": 0.6, "b": 0.4}]
    )
    assert result["a"]["mean"] == pytest.approx(0.55)
    assert result["a"]["variance"] == pytest.approx(0.0025)
    assert result["b"]["mean"] == pytest.approx(0.45)
    assert result["b"]["variance"] == pytest.approx(0.0025)
    with pytest.raises(ValueError):
        adatempo.consensus([])
    with pytest.raises(ValueError):
        adatempo.consensus([{"a": 1.0}, {"b": 1.0}])
