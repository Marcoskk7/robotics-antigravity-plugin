"""Tests for diversity variant injection and the airbot_can expert hook."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
DATA_FLYWHEEL_SCRIPTS = HERE.parents[1] / "data-flywheel" / "scripts"
for path in (str(HERE), str(DATA_FLYWHEEL_SCRIPTS)):
    if path not in sys.path:
        sys.path.insert(0, path)

import adatempo
import appearance
import diversity
import mimicgen
from task import Task

ADATEMPO_CONFIG = {
    "phase_steps": {"approach": 100, "descend": 90, "close": 60, "lift": 90,
                    "transfer": 120, "lower": 90, "release": 50, "retreat": 90, "settle": 50},
    "free_phases": ["approach", "lift", "transfer", "retreat", "settle"],
    "contact_phases": ["descend", "close", "lower", "release"],
    "free_multiplier_range": [0.70, 1.40],
    "contact_multiplier_range": [0.85, 1.15],
    "min_steps": 20,
    "dwell": {"after": "close", "name": "grasp_hold", "max_steps": 25},
}
MIMICGEN_CONFIG = {
    "pregrasp_height_m": [0.06, 0.18],
    "approach_offset_xy_m": {"radius": [0.0, 0.03]},
    "lift_height_m": [0.06, 0.18],
    "transfer_height_m": [0.06, 0.18],
    "transfer_detour_xy_m": {"radius": [0.0, 0.08]},
    "waypoint_noise_sigma_m": 0.002,
    "noise_clip_m": 0.006,
}


def make_fake_task():
    def build():
        return None, None, {}

    def initialize(model, robot, properties, seed):
        return {"seed": seed}, {
            "can_xy_m": [0.29, 0.07],
            "target_xy_m": [0.30, -0.10],
            "table_z_m": 0.0,
        }

    def expert(model, data, robot, properties, scene):
        if False:  # pragma: no cover - empty generator
            yield None

    def state(model, data, robot):
        return {}

    return Task(
        name="fake",
        instruction="fake task",
        control_dt=0.02,
        build=build,
        initialize=initialize,
        expert=expert,
        state=state,
    )


def test_wrap_task_appearance_is_on_by_default_and_opt_out_returns_same_task():
    task = make_fake_task()
    for spec in (None, {}, {"adatempo": None}, {"appearance": True}):
        wrapped = diversity.wrap_task(task, spec)
        assert wrapped is not task
        _, scene = wrapped.initialize(None, None, {}, 7)
        assert scene[diversity.DIVERSITY_KEY] == {"appearance": appearance.sample(7, 0, {})}
    assert diversity.wrap_task(task, {"appearance": None}) is task
    assert diversity.wrap_task(task, {"appearance": False}) is task
    assert diversity.wrap_task(task, {"appearance": None, "adatempo": None}) is task
    assert diversity.DIVERSITY_KEY == "diversity"


def test_wrap_task_injects_variant_without_mutating_scene():
    task = make_fake_task()
    wrapped = diversity.wrap_task(task, {"adatempo": ADATEMPO_CONFIG})
    assert wrapped is not task
    assert wrapped.name == task.name
    assert wrapped.expert is task.expert
    assert wrapped.build is task.build
    assert wrapped.state is task.state

    original_data, original_scene = task.initialize(None, None, {}, 7)
    data, scene = wrapped.initialize(None, None, {}, 7)
    assert data == original_data
    assert scene is not original_scene
    assert diversity.DIVERSITY_KEY not in original_scene
    assert scene[diversity.DIVERSITY_KEY] == {
        "adatempo": adatempo.sample(7, 0, ADATEMPO_CONFIG),
        "appearance": appearance.sample(7, 0, {}),
    }
    for key, value in original_scene.items():
        assert scene[key] == value

    no_appearance = diversity.wrap_task(task, {"adatempo": ADATEMPO_CONFIG, "appearance": None})
    _, scene_only_tempo = no_appearance.initialize(None, None, {}, 7)
    assert scene_only_tempo[diversity.DIVERSITY_KEY] == {
        "adatempo": adatempo.sample(7, 0, ADATEMPO_CONFIG)
    }


def test_wrap_task_deterministic_and_attempt_sensitive():
    task = make_fake_task()
    wrapped = diversity.wrap_task(task, {"mimicgen": MIMICGEN_CONFIG})
    _, first = wrapped.initialize(None, None, {}, 17)
    _, second = wrapped.initialize(None, None, {}, 17)
    _, other_seed = wrapped.initialize(None, None, {}, 18)
    _, other_attempt = diversity.wrap_task(
        task, {"mimicgen": MIMICGEN_CONFIG}, attempt=1
    ).initialize(None, None, {}, 17)
    first_variant = first[diversity.DIVERSITY_KEY]["mimicgen"]
    assert first_variant == second[diversity.DIVERSITY_KEY]["mimicgen"]
    assert first_variant != other_seed[diversity.DIVERSITY_KEY]["mimicgen"]
    assert first_variant != other_attempt[diversity.DIVERSITY_KEY]["mimicgen"]


def test_wrap_task_both_modalities_are_independent_and_serializable():
    task = make_fake_task()
    both_spec = {"adatempo": ADATEMPO_CONFIG, "mimicgen": MIMICGEN_CONFIG}
    wrapped = diversity.wrap_task(task, both_spec, attempt=2)
    _, scene = wrapped.initialize(None, None, {}, 23)
    variant = scene[diversity.DIVERSITY_KEY]
    assert set(variant) == {"adatempo", "mimicgen", "appearance"}
    assert variant["adatempo"] == adatempo.sample(23, 2, ADATEMPO_CONFIG)
    assert variant["mimicgen"] == mimicgen.sample(23, 2, MIMICGEN_CONFIG)
    assert variant["appearance"] == appearance.sample(23, 2, {})
    assert json.loads(json.dumps(variant)) == variant

    single_ad = diversity.wrap_task(
        task, {"adatempo": ADATEMPO_CONFIG}, attempt=2
    ).initialize(None, None, {}, 23)[1][diversity.DIVERSITY_KEY]
    single_mg = diversity.wrap_task(
        task, {"mimicgen": MIMICGEN_CONFIG}, attempt=2
    ).initialize(None, None, {}, 23)[1][diversity.DIVERSITY_KEY]
    assert single_ad["adatempo"] == variant["adatempo"]
    assert single_ad["appearance"] == variant["appearance"]
    assert single_mg["mimicgen"] == variant["mimicgen"]
    assert single_mg["appearance"] == variant["appearance"]
    assert diversity.sample_variant(23, 2, both_spec) == variant


def test_wrap_task_rejects_unknown_modality():
    task = make_fake_task()
    with pytest.raises(ValueError):
        diversity.wrap_task(task, {"bogus": {}})
    with pytest.raises(TypeError):
        diversity.wrap_task(task, [("adatempo", ADATEMPO_CONFIG)])


def test_wrap_task_graspgenx_requires_external_sampler():
    task = make_fake_task()
    with pytest.raises(ValueError):
        diversity.wrap_task(task, {"graspgenx": {}})
    with pytest.raises(ValueError):
        diversity.wrap_task(task, {"graspgenx": {}}, external_samplers={})
    with pytest.raises(ValueError):
        diversity.wrap_task(task, {"graspgenx": {}}, external_samplers={"graspgenx": None})
    with pytest.raises(ValueError):
        diversity.wrap_task(task, {"graspgenx": {}}, external_samplers=[("graspgenx", lambda *a: {})])
    sampler = lambda *args: {"kind": "graspgenx"}  # noqa: E731
    assert diversity.wrap_task(
        task, {"appearance": None}, external_samplers={"graspgenx": sampler}
    ) is task
    assert diversity.wrap_task(
        task, {"graspgenx": None, "appearance": None}, external_samplers={"graspgenx": sampler}
    ) is task


def test_wrap_task_graspgenx_calls_sampler_after_base_initialize():
    task = make_fake_task()
    calls = []
    variant = {"kind": "graspgenx", "tcp_pose": np.eye(4).tolist(), "approach": [0.0, 0.0, -1.0]}

    def sampler(model, data, robot, properties, scene, seed, attempt, config):
        calls.append((model, data, robot, properties, scene, seed, attempt, config))
        assert diversity.DIVERSITY_KEY not in scene
        return variant

    spec = {
        "adatempo": ADATEMPO_CONFIG,
        "mimicgen": MIMICGEN_CONFIG,
        "graspgenx": {"min_confidence": 0.8},
    }
    wrapped = diversity.wrap_task(
        task, spec, attempt=3, external_samplers={"graspgenx": sampler}
    )
    model, robot, props = object(), object(), {"bbox_size_m": [0.06, 0.06, 0.122]}
    data, scene = wrapped.initialize(model, robot, props, 23)

    assert data == {"seed": 23}
    assert len(calls) == 1
    call_model, call_data, call_robot, call_props, base_scene, seed, attempt, config = calls[0]
    assert call_model is model and call_data == data
    assert call_robot is robot and call_props is props
    assert seed == 23 and attempt == 3 and config == {"min_confidence": 0.8}
    assert base_scene == {
        "can_xy_m": [0.29, 0.07],
        "target_xy_m": [0.30, -0.10],
        "table_z_m": 0.0,
    }
    assert diversity.DIVERSITY_KEY not in base_scene
    variants = scene[diversity.DIVERSITY_KEY]
    assert variants["graspgenx"] == variant
    assert variants["adatempo"] == adatempo.sample(23, 3, ADATEMPO_CONFIG)
    assert variants["mimicgen"] == mimicgen.sample(23, 3, MIMICGEN_CONFIG)
    assert variants["appearance"] == appearance.sample(23, 3, {})
    assert json.loads(json.dumps(variants)) == variants
    _, original_scene = task.initialize(model, robot, props, 23)
    assert diversity.DIVERSITY_KEY not in original_scene


def test_sample_variant_rejects_graspgenx():
    with pytest.raises(ValueError):
        diversity.sample_variant(1, 0, {"graspgenx": {}})


def _load_airbot_can_task():
    path = (
        HERE.parents[1]
        / "data-flywheel"
        / "references"
        / "examples"
        / "airbot_can"
        / "task.py"
    )
    spec = importlib.util.spec_from_file_location("airbot_can_task", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _FakeRobot:
    tcp = 0
    q = np.array([0, 1, 2])
    arm_ctrl = np.array([0, 1, 2])
    grip_ctrl = 3
    rotation = np.eye(3)
    open_ctrl = 0.04
    close_ctrl = -0.01

    def ik(self, target, rotation, previous_q):
        return np.zeros(3), 0.0


class _FakeData:
    def __init__(self):
        self.site_xpos = np.zeros((1, 3))
        self.qpos = np.zeros(3)


def _airbot_fixture(tmp_path):
    module = _load_airbot_can_task()
    (tmp_path / "properties.json").write_text(json.dumps({"revision": "test-rev"}))
    task = module.make_task(tmp_path)
    model = SimpleNamespace(nu=4)
    robot = _FakeRobot()
    properties = {"bbox_size_m": [0.06, 0.06, 0.122]}
    scene = {"can_xy_m": [0.29, 0.07], "target_xy_m": [0.30, -0.10], "table_z_m": 0.0}
    return module, task, model, robot, properties, scene


def _run_airbot_expert(task, model, robot, properties, scene, **kwargs):
    return list(task.expert(model, _FakeData(), robot, properties, scene, **kwargs))


def test_airbot_expert_baseline_matches_plan(tmp_path):
    module, task, model, robot, properties, scene = _airbot_fixture(tmp_path)
    steps = _run_airbot_expert(task, model, robot, properties, scene)
    schedule = module.plan(
        np.zeros(3),
        scene["can_xy_m"],
        scene["target_xy_m"],
        properties["bbox_size_m"][2],
        scene["table_z_m"],
        robot.open_ctrl,
        robot.close_ctrl,
    )
    expected = list(module.commands(schedule))
    assert len(steps) == 740
    assert len(expected) == 740
    for step, (_, name, target, _grip) in zip(steps, expected):
        assert step.name == name
        assert np.allclose(step.extra["tcp_target_m"], target)
        assert step.extra["ik_residual"] == 0.0


def test_airbot_expert_applies_mimicgen_then_adatempo(tmp_path):
    module, task, model, robot, properties, scene = _airbot_fixture(tmp_path)
    motion_config = {**MIMICGEN_CONFIG, "transfer_detour_xy_m": {"radius": [0.02, 0.08]}}
    motion_variant = mimicgen.sample(5, 0, motion_config)
    tempo_variant = adatempo.sample(5, 0, ADATEMPO_CONFIG)
    diverse_scene = {
        **scene,
        diversity.DIVERSITY_KEY: {
            "adatempo": tempo_variant,
            "mimicgen": motion_variant,
        },
    }
    steps = _run_airbot_expert(task, model, robot, properties, diverse_scene)
    schedule = module.plan(
        np.zeros(3),
        scene["can_xy_m"],
        scene["target_xy_m"],
        properties["bbox_size_m"][2],
        scene["table_z_m"],
        robot.open_ctrl,
        robot.close_ctrl,
    )
    composed = adatempo.retime(
        mimicgen.transform(schedule, motion_variant, control_dt=module.CONTROL_DT),
        tempo_variant,
        control_dt=module.CONTROL_DT,
    )
    expected = list(module.commands(composed))
    assert len(steps) == 740
    assert len(expected) == 740
    for step, (_, name, target, _grip) in zip(steps, expected):
        assert step.name == name
        assert np.allclose(step.extra["tcp_target_m"], target)
    phase_runs = []
    for step in steps:
        if not phase_runs or phase_runs[-1] != step.name:
            phase_runs.append(step.name)
    assert phase_runs.index("transfer") < phase_runs.index("lower")
    assert sum(1 for step in steps if step.name == "transfer") == tempo_variant["phase_steps"]["transfer"]
    if tempo_variant["dwell_steps"] > 0:
        assert "grasp_hold" in phase_runs


def test_airbot_expert_failure_transform_ignores_diversity(tmp_path):
    module, task, model, robot, properties, scene = _airbot_fixture(tmp_path)
    diverse_scene = {
        **scene,
        diversity.DIVERSITY_KEY: {
            "adatempo": adatempo.sample(2, 0, ADATEMPO_CONFIG),
            "mimicgen": mimicgen.sample(2, 0, MIMICGEN_CONFIG),
        },
    }
    transform_fn = lambda schedule: module.transform(schedule, "never_close")  # noqa: E731
    baseline = _run_airbot_expert(
        task, model, robot, properties, scene, transform_fn=transform_fn
    )
    diverse = _run_airbot_expert(
        task, model, robot, properties, diverse_scene, transform_fn=transform_fn
    )
    assert len(baseline) == 740 and len(diverse) == 740
    for left, right in zip(baseline, diverse):
        assert left.name == right.name
        assert np.allclose(left.extra["tcp_target_m"], right.extra["tcp_target_m"])
