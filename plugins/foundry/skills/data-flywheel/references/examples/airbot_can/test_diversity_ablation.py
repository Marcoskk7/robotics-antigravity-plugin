"""Fast unit tests for the AIRBOT can diversity ablation runner.

No asset download, no simulation, no training: pure helpers, synthetic results
and CLI parsing only.
"""

from __future__ import annotations

import copy
import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import diversity_ablation as da  # noqa: E402
import run_diversity_ablation as cli  # noqa: E402


@pytest.fixture(scope="module")
def can_task():
    return da.common.load_can_task_module()


GRASPX_DEFAULT_CONFIG = {
    "gripper_name": "airbot_g2",
    "num_grasps": 1000,
    "min_confidence": 0.7,
    "pregrasp_offset_m": 0.10,
    "min_clearance_m": 0.0,
    "ik_residual_max": 1e-3,
    "point_count": 3000,
    "min_seated": 0,
}


@pytest.fixture
def graspgenx_stub(monkeypatch):
    calls = []
    sampler_value = lambda *args, **kwargs: {"kind": "graspgenx"}  # noqa: E731

    def make_sampler(asset_dir):
        calls.append(Path(asset_dir))
        return sampler_value

    module = types.SimpleNamespace(
        DEFAULT_CONFIG=copy.deepcopy(GRASPX_DEFAULT_CONFIG),
        make_sampler=make_sampler,
    )
    monkeypatch.setitem(sys.modules, "graspgenx_task", module)
    return types.SimpleNamespace(module=module, calls=calls, sampler=sampler_value)


def test_nominal_phase_steps_derived_from_task_plan(can_task):
    steps = da.nominal_phase_steps(can_task)
    schedule = can_task.plan(
        np.zeros(3),
        np.mean(np.asarray(can_task.CAN_XY, dtype=np.float64), axis=1),
        np.mean(np.asarray(can_task.TARGET_XY, dtype=np.float64), axis=1),
        0.0,
        can_task.TABLE_Z,
        0.0,
        1.0,
    )
    expected = {
        str(name): int(round(float(duration) / can_task.CONTROL_DT))
        for name, duration, *_ in schedule
    }
    assert steps == expected
    assert sum(steps.values()) == can_task.STEPS == 740
    assert list(steps) == [
        "approach", "descend", "close", "lift", "transfer",
        "lower", "release", "retreat", "settle",
    ]

    fake = types.SimpleNamespace(
        plan=lambda *args: [
            ("approach", 1.5, None, None, 0.0, 0.0),
            ("descend", 0.5, None, None, 0.0, 0.0),
        ],
        CONTROL_DT=0.5,
        STEPS=4,
        CAN_XY=can_task.CAN_XY,
        TARGET_XY=can_task.TARGET_XY,
        TABLE_Z=0.0,
    )
    assert da.nominal_phase_steps(fake) == {"approach": 3, "descend": 1}


def test_arm_specs_and_configs(can_task, monkeypatch):
    assert da.ARMS == (
        "baseline", "adatempo", "mimicgen", "both", "graspgenx", "all"
    )
    assert list(da.ARM_MODALITIES) == list(da.ARMS)
    # The historical four arms never touch graspgenx_task.
    monkeypatch.setitem(sys.modules, "graspgenx_task", None)
    specs = da.build_arm_specs(
        can_task, ["baseline", "adatempo", "mimicgen", "both"]
    )
    assert list(specs) == ["baseline", "adatempo", "mimicgen", "both"]
    assert specs["baseline"] is None
    phase_steps = da.nominal_phase_steps(can_task)
    assert set(specs["adatempo"]) == {"adatempo"}
    assert set(specs["mimicgen"]) == {"mimicgen"}
    assert set(specs["both"]) == {"adatempo", "mimicgen"}

    adatempo = specs["adatempo"]["adatempo"]
    assert adatempo["phase_steps"] == phase_steps
    assert sum(adatempo["phase_steps"].values()) == 740
    assert adatempo["free_phases"] == list(da.FREE_PHASES)
    assert adatempo["contact_phases"] == list(da.CONTACT_PHASES)
    assert set(adatempo["free_phases"]) | set(adatempo["contact_phases"]) == set(phase_steps)
    assert adatempo["free_multiplier_range"] == [0.70, 1.40]
    assert adatempo["contact_multiplier_range"] == [0.85, 1.15]
    assert adatempo["min_steps"] == 20
    assert adatempo["dwell"] == {"after": "close", "name": "grasp_hold", "max_steps": 25}

    mimicgen = specs["mimicgen"]["mimicgen"]
    assert set(mimicgen) == {
        "pregrasp_height_m",
        "approach_offset_xy_m",
        "lift_height_m",
        "transfer_height_m",
        "transfer_detour_xy_m",
        "waypoint_noise_sigma_m",
        "noise_clip_m",
    }
    assert mimicgen == da.MIMICGEN_CONFIG and mimicgen is not da.MIMICGEN_CONFIG
    assert specs["both"]["adatempo"] == adatempo
    assert specs["both"]["mimicgen"] == mimicgen

    import json

    assert json.loads(json.dumps(specs, allow_nan=False))

    subset = da.build_arm_specs(can_task, ["both", "baseline"])
    assert list(subset) == ["baseline", "both"]
    with pytest.raises(ValueError):
        da.build_arm_specs(can_task, ["unknown"])
    with pytest.raises(ValueError):
        da.build_arm_specs(can_task, ["baseline", "baseline"])
    assert da.parse_arms(" both, adatempo ") == ["adatempo", "both"]
    assert da.parse_arms("all, graspgenx, baseline") == [
        "baseline", "graspgenx", "all"
    ]
    with pytest.raises(ValueError):
        da.parse_arms("")


def test_six_arm_specs_with_graspgenx_stub(can_task, graspgenx_stub):
    specs = da.build_arm_specs(can_task)
    assert list(specs) == list(da.ARMS)
    assert specs["baseline"] is None
    for arm in ("adatempo", "mimicgen", "both"):
        assert "graspgenx" not in specs[arm]
    assert set(specs["graspgenx"]) == {"graspgenx"}
    assert set(specs["all"]) == {"adatempo", "mimicgen", "graspgenx"}
    assert specs["graspgenx"]["graspgenx"] == GRASPX_DEFAULT_CONFIG
    assert specs["all"]["graspgenx"] == GRASPX_DEFAULT_CONFIG
    assert specs["graspgenx"]["graspgenx"] is not specs["all"]["graspgenx"]
    assert specs["all"]["adatempo"] == specs["adatempo"]["adatempo"]
    assert specs["all"]["mimicgen"] == specs["mimicgen"]["mimicgen"]
    assert json.loads(json.dumps(specs, allow_nan=False))
    # Subset order is normalised to the fixed arm order.
    subset = da.build_arm_specs(can_task, ["all", "graspgenx", "both"])
    assert list(subset) == ["both", "graspgenx", "all"]
    # DEFAULT_CONFIG is copied, not mutated through the spec.
    specs["all"]["graspgenx"]["num_grasps"] = 1
    assert graspgenx_stub.module.DEFAULT_CONFIG["num_grasps"] == 1000


def test_graspgenx_module_missing_gives_clear_error(can_task, monkeypatch):
    monkeypatch.setitem(sys.modules, "graspgenx_task", None)
    old_arms = da.build_arm_specs(
        can_task, ["baseline", "adatempo", "mimicgen", "both"]
    )
    assert list(old_arms) == ["baseline", "adatempo", "mimicgen", "both"]
    with pytest.raises(RuntimeError) as excinfo:
        da.build_arm_specs(can_task, ["graspgenx"])
    assert "graspgenx_task.py" in str(excinfo.value)
    with pytest.raises(RuntimeError):
        da.build_arm_specs(can_task)


def test_external_samplers_and_wrap_task_dispatch(can_task, graspgenx_stub, monkeypatch):
    specs = da.build_arm_specs(can_task)
    asset_dir = Path("/tmp/foundry-assets/can_mjcf")
    samplers = da.build_external_samplers(asset_dir, specs)
    assert samplers == {"graspgenx": graspgenx_stub.sampler}
    assert graspgenx_stub.calls == [asset_dir]

    graspgenx_stub.calls.clear()
    assert (
        da.build_external_samplers(
            asset_dir, {"baseline": None, "both": specs["both"]}
        )
        is None
    )
    assert graspgenx_stub.calls == []

    calls = []

    def fake_wrap_task(task, spec, *, attempt=0, external_samplers=None):
        calls.append(
            {
                "task": task,
                "spec": spec,
                "attempt": attempt,
                "external_samplers": external_samplers,
            }
        )
        return ("wrapped", attempt, external_samplers)

    monkeypatch.setitem(
        sys.modules, "diversity", types.SimpleNamespace(wrap_task=fake_wrap_task)
    )
    base = object()
    sampler = graspgenx_stub.sampler
    assert da._candidate_task(base, "baseline", None, 0) is base
    wrapped = da._candidate_task(
        base,
        "graspgenx",
        specs["graspgenx"],
        2,
        external_samplers={"graspgenx": sampler},
    )
    assert wrapped == ("wrapped", 2, {"graspgenx": sampler})
    assert calls[-1]["task"] is base
    assert calls[-1]["spec"] is specs["graspgenx"]
    assert calls[-1]["attempt"] == 2
    assert calls[-1]["external_samplers"] == {"graspgenx": sampler}

    da._candidate_task(
        base,
        "both",
        specs["both"],
        1,
        external_samplers={"graspgenx": sampler},
    )
    assert calls[-1]["attempt"] == 1
    assert calls[-1]["external_samplers"] is None

    with pytest.raises(ValueError):
        da._candidate_task(base, "graspgenx", specs["graspgenx"], 0)
    with pytest.raises(ValueError):
        da._candidate_task(
            base, "graspgenx", specs["graspgenx"], 0, external_samplers={}
        )

    def legacy_wrap_task(task, spec, *, attempt=0):
        return ("legacy", attempt)

    monkeypatch.setitem(
        sys.modules, "diversity", types.SimpleNamespace(wrap_task=legacy_wrap_task)
    )
    with pytest.raises(RuntimeError, match="external_samplers"):
        da._candidate_task(
            base,
            "graspgenx",
            specs["graspgenx"],
            0,
            external_samplers={"graspgenx": sampler},
        )
    assert da._candidate_task(base, "both", specs["both"], 0) == ("legacy", 0)


def test_collect_arm_dataset_accepts_external_samplers():
    import inspect

    parameters = inspect.signature(da.collect_arm_dataset).parameters
    assert "external_samplers" in parameters


def test_arm_specs_are_accepted_by_diversity_wrap_task(can_task):
    diversity = pytest.importorskip("diversity")
    from task import Task

    dummy = Task(
        name="toy",
        instruction="toy",
        control_dt=0.02,
        build=lambda: None,
        initialize=lambda model, robot, properties, seed: (None, {"seed": int(seed)}),
        expert=lambda *args: iter(()),
        state=lambda *args: {},
    )
    assert diversity.wrap_task(dummy, {"appearance": None}, attempt=0) is dummy
    _, default_scene = diversity.wrap_task(dummy, None, attempt=0).initialize(
        None, None, None, 123
    )
    assert set(default_scene["diversity"]) == {"appearance"}
    specs = da.build_arm_specs(can_task, ["adatempo", "mimicgen", "both"])
    for arm in ("adatempo", "mimicgen", "both"):
        wrapped = diversity.wrap_task(dummy, specs[arm], attempt=0)
        _, scene = wrapped.initialize(None, None, None, 123)
        variant = scene["diversity"]
        assert set(variant) == set(specs[arm]) | {"appearance"}
        for modality, node in variant.items():
            assert node["kind"] == modality
        _, scene_again = wrapped.initialize(None, None, None, 123)
        assert scene_again["diversity"] == variant
        _, scene_other_attempt = diversity.wrap_task(
            dummy, specs[arm], attempt=1
        ).initialize(None, None, None, 123)
        assert scene_other_attempt["diversity"] != variant
        import json

        assert json.loads(json.dumps(variant, allow_nan=False))


def test_seed_selection_and_validation():
    train = list(range(200))
    assert da.select_train_seeds(train, False) == train
    assert da.select_train_seeds(train, True) == [0, 1, 2, 3, 4, 5]
    with pytest.raises(ValueError):
        da.select_train_seeds(list(range(199)), False)
    with pytest.raises(ValueError):
        da.select_train_seeds([0, 1], True)
    with pytest.raises(ValueError):
        da.select_train_seeds([0, 1, 1, 2, 3, 4], True)
    with pytest.raises(ValueError):
        da.select_train_seeds([True, 1, 2, 3, 4, 5], True)
    with pytest.raises(ValueError):
        da.select_train_seeds([0, 1, 2, 3, 4, True], True)

    held = list(range(10000, 10050))
    assert da.select_held_out_seeds(held, False) == held
    assert da.select_held_out_seeds(held, True) == [10000, 10001, 10002]
    with pytest.raises(ValueError):
        da.select_held_out_seeds(held[:-1], False)
    with pytest.raises(ValueError):
        da.select_held_out_seeds([10000, 10001, 10002, 10002], True)
    with pytest.raises(ValueError):
        da.select_held_out_seeds([10000, 10001], True)

    assert da.validate_dataset_seeds([0, 1, 2], [0, 1, 2]) == [0, 1, 2]
    with pytest.raises(ValueError):
        da.validate_dataset_seeds([1, 0], [0, 1])
    with pytest.raises(ValueError):
        da.validate_dataset_seeds([0, 0], [0, 0])

    loaded_train = da.common.load_train_seeds()
    loaded_held = da.common.load_held_out_seeds(train_seeds=loaded_train)
    assert len(loaded_train) == 200 and len(loaded_held) == 50
    assert not set(loaded_train) & set(loaded_held)


def test_smoke_scale_and_recipe_settings():
    formal = da.recipe_settings(False)
    smoke = da.recipe_settings(True)
    assert formal == da.common.RECIPE_SETTINGS
    assert formal["updates"] == 12000
    assert smoke["updates"] == 50
    assert {k: v for k, v in smoke.items() if k != "updates"} == {
        k: v for k, v in formal.items() if k != "updates"
    }
    assert da.expected_scale(False) == {
        "train_seed_count": 200,
        "held_out_seed_count": 50,
        "training_seeds": [17, 29, 43],
        "updates": 12000,
        "max_attempts": 5,
    }
    assert da.expected_scale(True) == {
        "train_seed_count": 6,
        "held_out_seed_count": 3,
        "training_seeds": [17],
        "updates": 50,
        "max_attempts": 5,
    }


def test_paired_bootstrap_is_deterministic_and_validated():
    arm = [1, 0, 1, 1, 0, 0, 1, 0]
    base = [0, 0, 1, 0, 0, 0, 0, 0]
    first = da.paired_bootstrap_diff(arm, base, n_bootstrap=2000)
    second = da.paired_bootstrap_diff(arm, base, n_bootstrap=2000)
    assert first == second
    assert first["mean"] == pytest.approx(3.0 / 8.0)
    assert first["n_pairs"] == 8 and first["n_bootstrap"] == 2000
    assert first["rng_seed"] == da.BOOTSTRAP_RNG_SEED
    low, high = first["ci95"]
    assert -1.0 <= low <= high <= 1.0
    assert low > 0.0

    zeros = da.paired_bootstrap_diff([0, 0, 1], [0, 0, 1], n_bootstrap=100)
    assert zeros["mean"] == 0.0 and zeros["ci95"] == [0.0, 0.0]

    with pytest.raises(ValueError):
        da.paired_bootstrap_diff([1, 0], [0])
    with pytest.raises(ValueError):
        da.paired_bootstrap_diff([], [])
    with pytest.raises(ValueError):
        da.paired_bootstrap_diff([2, 0], [0, 0], n_bootstrap=10)
    with pytest.raises(ValueError):
        da.paired_bootstrap_diff([1, 0], [0, 0], n_bootstrap=0)


def test_wilson_and_student_aggregation():
    epochs = [100, 101, 102]
    records = [
        {
            "arm": "baseline",
            "training_seed": seed,
            "episodes": [
                {"seed": epoch, "success": index < 1}
                for index, epoch in enumerate(epochs)
            ],
            "successes": 1,
            "results_path": f"eval/baseline/seed_{seed}/results.json",
        }
        for seed in (17, 29)
    ] + [
        {
            "arm": "adatempo",
            "training_seed": seed,
            "episodes": [
                {"seed": epoch, "success": index < 2}
                for index, epoch in enumerate(epochs)
            ],
            "successes": 2,
            "results_path": f"eval/adatempo/seed_{seed}/results.json",
        }
        for seed in (17, 29)
    ]
    summary = da.aggregate_student_evaluation(
        records, ["baseline", "adatempo"], [17, 29], epochs
    )
    baseline = summary["baseline"]
    assert baseline["pooled"]["successes"] == 2
    assert baseline["pooled"]["trials"] == 6
    assert baseline["pooled"]["wilson95"] == da.wilson(2, 6)
    assert baseline["paired_diff_vs_baseline"] is None
    assert [m["successes"] for m in baseline["models"]] == [1, 1]

    adatempo = summary["adatempo"]
    assert adatempo["pooled"]["successes"] == 4
    assert adatempo["pooled"]["trials"] == 6
    assert adatempo["pooled"]["wilson95"] == da.wilson(4, 6)
    diff = adatempo["paired_diff_vs_baseline"]
    assert diff["mean"] == pytest.approx(2.0 / 6.0)
    assert diff["n_pairs"] == 6

    with pytest.raises(ValueError):
        da.aggregate_student_evaluation(records[:-1], ["baseline", "adatempo"], [17, 29], epochs)
    wrong_order = copy.deepcopy(records)
    wrong_order[0]["episodes"] = list(reversed(wrong_order[0]["episodes"]))
    with pytest.raises(ValueError):
        da.aggregate_student_evaluation(wrong_order, ["baseline", "adatempo"], [17, 29], epochs)
    duplicate = records + [records[0]]
    with pytest.raises(ValueError):
        da.aggregate_student_evaluation(duplicate, ["baseline", "adatempo"], [17, 29], epochs)
    with pytest.raises(ValueError):
        da.aggregate_student_evaluation(records, ["baseline", "adatempo"], [17, 29], [])
    with pytest.raises(ValueError):
        da.wilson(2, 1)


def test_diversity_metrics_pure_helpers():
    counts = da.phase_step_counts(["a", "a", "b", "b", "b"], total_steps=5)
    assert counts == {"a": 2, "b": 3}
    with pytest.raises(ValueError):
        da.phase_step_counts(["a"], total_steps=2)
    with pytest.raises(ValueError):
        da.phase_step_counts([])

    tempo = da.summarize_tempo(
        [{"a": 4, "b": 6}, {"a": 6, "b": 4}], 10, preferred_order=["a", "b"]
    )
    assert tempo["phase_order"] == ["a", "b"]
    assert tempo["phase_steps_mean"] == {"a": 5.0, "b": 5.0}
    assert tempo["phase_steps_std"] == {"a": 1.0, "b": 1.0}
    assert tempo["phase_steps_std_mean"] == pytest.approx(1.0)
    assert tempo["relative_tempo_std_mean_across_phases"] == pytest.approx(0.1)
    missing = da.summarize_tempo([{"a": 10}, {"a": 5, "b": 5}], 10)
    assert missing["phase_steps_mean"]["b"] == pytest.approx(2.5)
    assert missing["phase_steps_std"]["b"] == pytest.approx(2.5)
    with pytest.raises(ValueError):
        da.summarize_tempo([{"a": 9}], 10)
    with pytest.raises(ValueError):
        da.summarize_tempo([], 10)

    ctrl1 = np.array([[0.0, 0.0], [1.0, 2.0], [2.0, 4.0]])
    ctrl2 = np.array([[0.0, 0.0], [3.0, 6.0], [6.0, 12.0]])
    action = da.summarize_action_diffs([ctrl1, ctrl2])
    assert action["episodes"] == 2 and action["steps"] == 3 and action["actuators"] == 2
    assert action["ctrl_first_diff_variance_by_actuator"] == pytest.approx([1.0, 4.0])
    assert action["ctrl_first_diff_variance_mean"] == pytest.approx(2.5)
    with pytest.raises(ValueError):
        da.summarize_action_diffs([ctrl1, np.zeros((2, 2))])
    with pytest.raises(ValueError):
        da.summarize_action_diffs([])

    base = {1: np.zeros((3, 7)), 2: np.zeros((3, 7))}
    arm = {
        1: np.tile([3.0, 4.0, 0.0, 0.0, 0.0, 0.0, 0.0], (3, 1)),
        2: np.zeros((3, 7)),
    }
    deviation = da.trajectory_deviation(arm, base)
    assert deviation["seeds_compared"] == 2
    assert deviation["mean_m"] == pytest.approx(2.5)
    assert deviation["median_m"] == pytest.approx(2.5)
    assert deviation["min_m"] == pytest.approx(0.0)
    assert deviation["max_m"] == pytest.approx(5.0)
    empty = da.trajectory_deviation({}, base)
    assert empty["seeds_compared"] == 0 and empty["mean_m"] is None
    with pytest.raises(ValueError):
        da.trajectory_deviation({1: np.zeros((2, 7))}, base)


def test_variant_distribution_summary():
    ad1 = {"kind": "adatempo", "dwell_steps": 0, "phase_steps": {"approach": 100}}
    ad2 = {"kind": "adatempo", "dwell_steps": 5, "phase_steps": {"approach": 95}}
    mimic = {
        "kind": "mimicgen",
        "segments": {
            "grasp": {"pregrasp_height_m": 0.1, "approach_offset_xy_m": [0.03, 0.04]},
            "transport": {
                "lift_height_m": 0.2,
                "transfer_height_m": 0.15,
                "transfer_detour_xy_m": [0.0, 0.08],
            },
        },
        "noise": {"seed": 1, "sigma_m": 0.002},
    }
    both = {
        "adatempo": {"kind": "adatempo", "dwell_steps": 5},
        "mimicgen": copy.deepcopy(mimic),
    }
    summary = da.summarize_variants([ad1, ad2, mimic, both, None])
    assert summary["episodes"] == 5
    assert summary["nonempty"] == 4
    assert summary["distinct"] == 4
    assert summary["kind_episode_counts"] == {"adatempo": 3, "mimicgen": 2}
    assert summary["dwell_steps_histogram"] == {"0": 1, "5": 2}
    stats = summary["mimicgen_segment_stats"]
    assert stats["pregrasp_height_m"]["mean"] == pytest.approx(0.1)
    assert stats["approach_offset_norm_m"]["mean"] == pytest.approx(0.05)
    assert stats["transfer_detour_norm_m"]["mean"] == pytest.approx(0.08)
    assert stats["noise_sigma_m"]["mean"] == pytest.approx(0.002)
    empty = da.summarize_variants([None, None])
    assert empty["distinct"] == 0 and empty["kind_episode_counts"] == {}
    assert empty["graspgenx_stats"] == {}


def test_variant_distribution_summary_graspgenx():
    gx = {
        "kind": "graspgenx",
        "tcp_pose": [
            [1.0, 0.0, 0.0, 0.25],
            [0.0, 1.0, 0.0, 0.30],
            [0.0, 0.0, 1.0, 0.08],
            [0.0, 0.0, 0.0, 1.0],
        ],
        "approach": [0.0, 0.0, -1.0],
        "confidence": 0.85,
        "pitch_deg": 90.0,
        "pregrasp_offset_m": 0.10,
        "n_candidates": 40,
        "n_validated": 12,
        "candidate_rank": 3,
    }
    gx2 = {
        "kind": "graspgenx",
        "tcp_pose": [
            [1.0, 0.0, 0.0, 0.20],
            [0.0, 1.0, 0.0, 0.25],
            [0.0, 0.0, 1.0, 0.09],
            [0.0, 0.0, 0.0, 1.0],
        ],
        "confidence": 0.75,
        "pitch_deg": 82.0,
    }
    bare = {"graspgenx": {"kind": "graspgenx"}}
    all_variant = {
        "adatempo": {"kind": "adatempo", "dwell_steps": 0},
        "mimicgen": {"kind": "mimicgen"},
        "graspgenx": copy.deepcopy(gx),
    }
    summary = da.summarize_variants(
        [{"graspgenx": gx}, gx2, bare, all_variant, None]
    )
    assert summary["kind_episode_counts"] == {
        "adatempo": 1,
        "graspgenx": 4,
        "mimicgen": 1,
    }
    stats = summary["graspgenx_stats"]
    assert stats["confidence"]["count"] == 3
    assert stats["confidence"]["mean"] == pytest.approx((0.85 + 0.75 + 0.85) / 3)
    assert stats["pitch_deg"]["mean"] == pytest.approx((90.0 + 82.0 + 90.0) / 3)
    assert stats["tcp_z_m"]["mean"] == pytest.approx((0.08 + 0.09 + 0.08) / 3)
    assert stats["tcp_x_m"]["mean"] == pytest.approx((0.25 + 0.20 + 0.25) / 3)
    assert stats["n_candidates"]["count"] == 2
    assert stats["pregrasp_offset_m"]["count"] == 2


def _synthetic_students(arms, training_seeds, held_out_seeds, success_map):
    records = []
    for arm in arms:
        for index, seed in enumerate(training_seeds):
            count = int(success_map[arm][index])
            episodes = [
                {"seed": epoch, "success": position < count}
                for position, epoch in enumerate(held_out_seeds)
            ]
            records.append(
                {
                    "arm": arm,
                    "training_seed": seed,
                    "episodes": episodes,
                    "successes": count,
                    "results_path": f"eval/{arm}/seed_{seed}/results.json",
                }
            )
    return da.aggregate_student_evaluation(
        records, arms, training_seeds, held_out_seeds
    )


def _synthetic_results(smoke=False):
    arms = list(da.ARMS)
    if smoke:
        train_count, held_count = 6, 3
        training_seeds = [17]
        settings = da.recipe_settings(True)
        success_map = {
            "baseline": [1],
            "adatempo": [2],
            "mimicgen": [2],
            "both": [2],
            "graspgenx": [2],
            "all": [3],
        }
    else:
        train_count, held_count = 200, 50
        training_seeds = [17, 29, 43]
        settings = da.recipe_settings(False)
        success_map = {
            "baseline": [30, 30, 30],
            "adatempo": [40, 45, 35],
            "mimicgen": [35, 35, 35],
            "both": [48, 47, 49],
            "graspgenx": [38, 36, 40],
            "all": [49, 50, 48],
        }
    held_out_seeds = list(range(10000, 10000 + held_count))
    collection = {}
    data_side = {}
    for index, arm in enumerate(arms):
        rate = 1.0 if arm == "baseline" else 0.9
        attempts = 1.0 if arm == "baseline" else 1.1
        collection[arm] = {
            "arm": arm,
            "smoke": smoke,
            "episodes": train_count,
            "max_attempts": da.MAX_ATTEMPTS,
            "first_attempt_pass_rate": rate,
            "mean_attempts": attempts,
            "failures_by_attempt": [
                {"attempt": 0, "total": 0, "reasons": {}},
                {"attempt": 1, "total": 0, "reasons": {}},
            ],
            "variant_distribution": {"distinct": 0, "episodes": train_count},
        }
        data_side[arm] = {
            "episodes": train_count,
            "first_attempt_pass_rate": rate,
            "mean_attempts": attempts,
            "trajectory_deviation_vs_baseline_mean_m": 0.0 if arm == "baseline" else 0.01 * index,
            "trajectory_deviation_vs_baseline_median_m": 0.0 if arm == "baseline" else 0.01 * index,
            "phase_steps_std_mean": 0.0 if arm == "baseline" else 2.0 * index,
        }
    config = {
        "max_attempts": da.MAX_ATTEMPTS,
        "train_seed_count": train_count,
        "held_out_seed_count": held_count,
        "training_seeds": training_seeds,
        "updates": settings["updates"],
        "recipe_settings": settings,
        "bootstrap": {
            "rng_seed": da.BOOTSTRAP_RNG_SEED,
            "resamples": da.BOOTSTRAP_RESAMPLES,
        },
    }
    provenance = {
        "judge_sha256": {"judge.py": "a" * 64},
        "judge_frozen_sha256": "b" * 64,
        "train_seeds_sha256": "c" * 64,
        "held_out_seeds_sha256": "d" * 64,
        "git_head": "7a67bb4" + "0" * 33,
        "date_utc": "2026-12-27T00:00:00+00:00",
        "asset_revisions": {"airbot_play_g2": "rev-airbot", "simready_can": "rev-can"},
    }
    return da.build_results_payload(
        task_name="airbot-can",
        smoke=smoke,
        arms=arms,
        config=config,
        collection=collection,
        data_side=data_side,
        students=_synthetic_students(
            arms, training_seeds, held_out_seeds, success_map
        ),
        provenance=provenance,
    )


def test_report_generation_from_synthetic_results():
    results = _synthetic_results(smoke=False)
    da.validate_results_payload(results)
    da.validate_results_payload(results, require_formal=True)
    report = da.render_report(results)
    assert "Table A" in report and "Table B" in report
    for arm in da.ARMS:
        assert f"`{arm}`" in report
    assert "90/150 (60.00%)" in report
    assert "144/150 (96.00%)" in report
    assert "147/150 (98.00%)" in report
    assert "Wilson 95% CI" in report
    assert "paired diff vs baseline" in report
    assert "Highest point estimate: `all`" in report
    assert "`all` vs baseline paired diff" in report
    for arm in ("graspgenx", "all"):
        assert report.count(f"| `{arm}` |") == 2
    assert "a" * 64 in report and "c" * 64 in report and "d" * 64 in report
    assert "7a67bb4" in report
    assert "2026-12-27T00:00:00+00:00" in report
    assert "smoke: `false`" in report
    assert "SMOKE" not in report
    assert report.endswith("\n")


def test_smoke_marking_and_formal_validation():
    smoke = _synthetic_results(smoke=True)
    da.validate_results_payload(smoke)
    with pytest.raises(ValueError):
        da.validate_results_payload(smoke, require_formal=True)
    report = da.render_report(smoke)
    assert report.startswith("# SMOKE RUN")
    assert "not formal results" in report
    assert "smoke: `true`" in report
    assert "seed_29" not in report
    assert "seed_17" in report
    assert smoke["arms"] == list(da.ARMS)
    assert set(smoke["collection"]) == set(da.ARMS)
    assert all(row["smoke"] is True for row in smoke["collection"].values())
    for arm in da.ARMS:
        assert f"`{arm}`" in report
    assert "Highest point estimate: `all`" in report
    with pytest.raises(ValueError):
        da.validate_results_payload(copy.deepcopy(smoke | {"smoke": False}))

    formal = _synthetic_results(smoke=False)
    mislabeled = copy.deepcopy(formal)
    mislabeled["smoke"] = True
    with pytest.raises(ValueError):
        da.validate_results_payload(mislabeled)
    missing_flag = copy.deepcopy(formal)
    del missing_flag["smoke"]
    with pytest.raises(ValueError):
        da.validate_results_payload(missing_flag)
    wrong_recipe = copy.deepcopy(formal)
    wrong_recipe["config"]["updates"] = 50
    with pytest.raises(ValueError):
        da.validate_results_payload(wrong_recipe)
    wrong_count = copy.deepcopy(formal)
    wrong_count["data_side"]["baseline"]["episodes"] = 6
    with pytest.raises(ValueError):
        da.validate_results_payload(wrong_count)
    bad_attempts = copy.deepcopy(formal)
    bad_attempts["collection"]["both"]["failures_by_attempt"] = "not a list"
    with pytest.raises(ValueError):
        da.validate_results_payload(bad_attempts)
    assert formal["collection"]["adatempo"]["failures_by_attempt"][0]["attempt"] == 0


def test_cli_parse_args(tmp_path):
    args = cli.parse_args(
        ["--smoke", "--arms", "both, baseline", "--output-dir", str(tmp_path)]
    )
    assert args.smoke is True
    assert args.arms == ["baseline", "both"]
    assert args.output_dir == tmp_path
    defaults = cli.parse_args([])
    assert defaults.smoke is False
    assert defaults.arms == list(da.ARMS)
    assert defaults.arms == [
        "baseline", "adatempo", "mimicgen", "both", "graspgenx", "all"
    ]
    assert defaults.asset_dir is None
    subset = cli.parse_args(["--arms", "all, graspgenx, baseline"])
    assert subset.arms == ["baseline", "graspgenx", "all"]
    with pytest.raises(SystemExit):
        cli.parse_args(["--arms", "unknown"])
