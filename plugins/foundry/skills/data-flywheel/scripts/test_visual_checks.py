"""Tests for replay-time visual validity checks (``visual_checks.py``)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import mujoco
import numpy as np
import pytest

from collect import collect_dataset
from physical_checks import CheckResult
from replay import CameraRecorder, compose_renders, replay_file
from task import ExpertStep, Task
from visual_checks import (
    VisualCheckConfig,
    VisualCheckResult,
    VisualTarget,
    VisualValidityTracker,
    evaluate_episode_visibility,
    resolve_geom_ids,
    verify_dataset_visibility,
)

# Controllable synthetic scene:
# - front_cam looks along +Y toward target at (0, 0, 0.5)
# - side_cam looks along -X toward target at (0, 0, 0.5)
# - arm_blocker slides along X between front_cam and target (at y=-0.45)
# - eef_blocker slides along X right in front of target (at y=-0.16)
# - target_body slides along X so it can move out of FOV
SCENE_XML = """
<mujoco>
  <option timestep="0.01" gravity="0 0 0"/>
  <worldbody>
    <light pos="0 -2 2" dir="0 1 -1"/>
    <camera name="front_cam" pos="0 -1.2 0.5" xyaxes="1 0 0 0 0 1" fovy="50"/>
    <camera name="side_cam" pos="1.2 0 0.5" xyaxes="0 1 0 0 0 1" fovy="50"/>

    <body name="arm_root" pos="0 -0.45 0.5">
      <joint name="arm_slide" type="slide" axis="1 0 0"/>
      <geom name="arm_shell" type="box" size="0.18 0.02 0.18" rgba="0.8 0.2 0.2 1" contype="0" conaffinity="0"/>
    </body>

    <body name="eef_root" pos="0 -0.16 0.5">
      <joint name="eef_slide" type="slide" axis="1 0 0"/>
      <geom name="eef_finger" type="box" size="0.16 0.02 0.16" rgba="0.2 0.2 0.8 1"/>
    </body>

    <body name="target_obj" pos="0 0 0.5">
      <joint name="target_slide" type="slide" axis="1 0 0"/>
      <geom name="target_sphere" type="sphere" size="0.10" rgba="0.2 0.8 0.2 1"/>
    </body>
  </worldbody>
  <actuator>
    <position name="arm_act" joint="arm_slide" kp="200"/>
    <position name="eef_act" joint="eef_slide" kp="200"/>
    <position name="target_act" joint="target_slide" kp="200"/>
  </actuator>
</mujoco>
"""


def _build_scene():
    spec = mujoco.MjSpec.from_string(SCENE_XML)
    return spec.compile()


def _run_sequence(model, config, states_xyz, phases=None, dt=0.02, cameras=None):
    """Step through explicit (arm_x, eef_x, target_x) triples and evaluate."""
    data = mujoco.MjData(model)
    tracker = VisualValidityTracker(model, config, cameras=cameras or config.cameras)
    try:
        for step, (arm_x, eef_x, target_x) in enumerate(states_xyz):
            data.qpos[:] = [arm_x, eef_x, target_x]
            data.qvel[:] = 0.0
            data.time = step * dt
            mujoco.mj_forward(model, data)
            tracker(model, data, step)
        records = tracker.take()
    finally:
        tracker.close()
    result = evaluate_episode_visibility(
        records, config, control_dt=dt, phase_names=phases
    )
    return result, records


def test_resolve_geom_ids_and_validation():
    model = _build_scene()
    ids = resolve_geom_ids(model, bodies=("target_obj",), require_nonempty=True)
    assert ids == frozenset({mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "target_sphere")})
    with pytest.raises(ValueError, match="not found"):
        resolve_geom_ids(model, bodies=("does_not_exist",))
    with pytest.raises(ValueError, match="not found"):
        resolve_geom_ids(model, geoms=("no_such_geom",))
    with pytest.raises(ValueError, match="zero geoms"):
        resolve_geom_ids(model, prefixes=("nonexistent_",), require_nonempty=True)


def test_clear_scene_passes_and_ray_precheck_skips_amodal():
    model = _build_scene()
    config = VisualCheckConfig(
        targets=(VisualTarget(name="obj", bodies=("target_obj",)),),
        cameras=("front_cam",),
        image_size=(96, 96),
        arm_bodies=("arm_root",),
        eef_bodies=("eef_root",),
        ray_precheck=True,
    )
    # Move blockers far aside (x=1.5), target centered at x=0.
    result, _ = _run_sequence(model, config, [(1.5, 1.5, 0.0)] * 5)
    assert isinstance(result, CheckResult)
    assert isinstance(result, VisualCheckResult)
    assert result.passed and result.reason == "ok"
    assert result.values["obj_visible_frame_ratio"] == pytest.approx(1.0)
    assert result.values["obj_mean_visib_fract"] == pytest.approx(1.0)
    assert result.values["obj_max_invisible_duration_s"] == 0.0
    assert result.values["amodal_render_fraction"] == 0.0


def test_full_arm_occlusion_fails_v1_and_reports_agent_hint():
    model = _build_scene()
    config = VisualCheckConfig(
        targets=(VisualTarget(name="obj", bodies=("target_obj",)),),
        cameras=("front_cam",),
        image_size=(96, 96),
        arm_bodies=("arm_root",),
        eef_bodies=("eef_root",),
    )
    # Arm blocker directly between front_cam and target.
    result, _ = _run_sequence(
        model,
        config,
        [(0.0, 1.5, 0.0)] * 6,
        phases=["approach"] * 6,
    )
    assert not result.passed
    assert "obj:never_visible(arm_body)" in result.reason
    assert result.values["obj_visible_frame_ratio"] == 0.0
    assert result.values["obj_max_abnormal_invisible_duration_s"] == pytest.approx(6 * 0.02)
    assert result.values["max_arm_frame_occupancy"] > 0.05
    failures = result.diagnostics["failures"]
    assert len(failures) == 1
    assert failures[0]["primary_occluder"] == "arm_body"
    assert failures[0]["worst_camera"] == "front_cam"
    assert failures[0]["worst_phase"] == "approach"


def test_out_of_fov_target_fails_with_out_of_fov_occluder():
    model = _build_scene()
    config = VisualCheckConfig(
        targets=(VisualTarget(name="obj", bodies=("target_obj",)),),
        cameras=("front_cam",),
        image_size=(96, 96),
    )
    # Target far outside front_cam FOV.
    result, _ = _run_sequence(model, config, [(1.5, 1.5, 3.0)] * 4)
    assert not result.passed
    assert "out_of_fov" in result.reason
    assert result.values["obj_visible_frame_ratio"] == 0.0
    assert result.values["amodal_render_fraction"] == 0.0


def test_partial_occlusion_visib_fract_and_threshold_sensitivity():
    model = _build_scene()
    base = dict(
        targets=(VisualTarget(name="obj", bodies=("target_obj",)),),
        cameras=("front_cam",),
        image_size=(128, 128),
        arm_bodies=("arm_root",),
    )
    # Arm blocker shifted so it covers roughly half the target sphere.
    seq = [(0.18, 1.5, 0.0)] * 4
    res_loose, _ = _run_sequence(model, VisualCheckConfig(**base, min_visib_fract=0.15), seq)
    res_strict, _ = _run_sequence(model, VisualCheckConfig(**base, min_visib_fract=0.90), seq)
    frac = res_loose.values["obj_mean_visib_fract"]
    assert 0.2 < frac < 0.85
    assert res_loose.passed
    assert res_loose.values["obj_visible_frame_ratio"] == 1.0
    assert not res_strict.passed
    assert res_strict.values["obj_visible_frame_ratio"] == 0.0


def test_eef_phase_exemption_eliminates_grasp_false_positive():
    model = _build_scene()
    config = VisualCheckConfig(
        targets=(VisualTarget(name="obj", bodies=("target_obj",)),),
        cameras=("front_cam",),
        image_size=(96, 96),
        arm_bodies=("arm_root",),
        eef_bodies=("eef_root",),
        eef_exempt_phases=("grasp",),
        exempt_eef_on_contact=False,
        max_abnormal_invisible_duration_s=0.05,
    )
    # 2 visible frames in approach, 5 eef-occluded frames in grasp, 2 visible in release.
    seq = [(1.5, 1.5, 0.0)] * 2 + [(1.5, 0.0, 0.0)] * 5 + [(1.5, 1.5, 0.0)] * 2
    phases = ["approach"] * 2 + ["grasp"] * 5 + ["release"] * 2
    result, _ = _run_sequence(model, config, seq, phases=phases, dt=0.02)
    assert result.passed
    assert result.values["obj_max_invisible_duration_s"] == pytest.approx(5 * 0.02)
    assert result.values["obj_max_abnormal_invisible_duration_s"] == 0.0

    # Same occlusion during approach (non-exempt phase) should be flagged as abnormal.
    bad_phases = ["approach"] * 9
    result_bad, _ = _run_sequence(model, config, seq, phases=bad_phases, dt=0.02)
    assert not result_bad.passed
    assert result_bad.values["obj_max_abnormal_invisible_duration_s"] == pytest.approx(5 * 0.02)


def test_multiview_union_recovers_single_camera_occlusion():
    model = _build_scene()
    config = VisualCheckConfig(
        targets=(VisualTarget(name="obj", bodies=("target_obj",)),),
        cameras=("front_cam", "side_cam"),
        image_size=(96, 96),
        arm_bodies=("arm_root",),
    )
    # front_cam is completely blocked by arm_shell at (0, -0.45, 0.5),
    # while side_cam at (1.2, 0, 0.5) has a completely clear view of target.
    result, _ = _run_sequence(model, config, [(0.0, 1.5, 0.0)] * 5)
    assert result.passed
    assert result.values["obj_front_cam_visible_frame_ratio"] == 0.0
    assert result.values["obj_side_cam_visible_frame_ratio"] == 1.0
    assert result.values["obj_visible_frame_ratio"] == 1.0


def test_arm_lens_intrusion_threshold():
    model = _build_scene()
    # Check that optional max_arm_frame_occupancy catches large arm occupancy
    # even when the target is visible in side_cam.
    config = VisualCheckConfig(
        targets=(VisualTarget(name="obj", bodies=("target_obj",)),),
        cameras=("front_cam", "side_cam"),
        image_size=(96, 96),
        arm_bodies=("arm_root",),
        max_arm_frame_occupancy=0.05,
    )
    result, _ = _run_sequence(model, config, [(0.0, 1.5, 0.0)] * 3)
    assert not result.passed
    assert "lens_intrusion(front_cam)" in result.reason


def test_replay_integration_and_compose_renders_zero_physics_mutation(tmp_path):
    def build():
        spec = mujoco.MjSpec.from_string(SCENE_XML)
        return spec.compile(), None, {"model_xml": spec.to_xml()}

    def initialize(model, robot, properties, seed):
        data = mujoco.MjData(model)
        # seed 0: clear view; seed 1: blocked in front_cam
        data.qpos[:] = [1.5 if seed == 0 else 0.0, 1.5, 0.0]
        data.ctrl[:] = data.qpos[:]
        mujoco.mj_forward(model, data)
        return data, {"seed": seed}

    def expert(model, data, robot, properties, scene):
        arm_target = 1.5 if scene["seed"] == 0 else 0.0
        for step in range(5):
            yield ExpertStep(name="hold", ctrl=np.array([arm_target, 1.5, 0.0]))

    def state(model, data, robot):
        return {"qpos": data.qpos.copy(), "qvel": data.qvel.copy(), "time_s": data.time}

    task = Task(
        name="synthetic-vis",
        instruction="observe the green sphere",
        control_dt=0.02,
        build=build,
        initialize=initialize,
        expert=expert,
        state=state,
        cameras=("front_cam",),
        asset_revisions={"synthetic": "v1"},
    )
    built = task.build()
    hdf5_path = tmp_path / "demos.hdf5"
    collect_dataset(task, [0, 1], hdf5_path, build_result=built)

    config = VisualCheckConfig(
        targets=(VisualTarget(name="obj", bodies=("target_obj",)),),
        cameras=("front_cam",),
        image_size=(64, 64),
        arm_bodies=("arm_root",),
    )

    # 1. Dataset-level verification
    summary = verify_dataset_visibility(task, built, hdf5_path, config)
    assert summary["episodes"] == 2
    assert summary["accepted"] == 1
    assert summary["rejected"] == 1
    assert summary["pass_rate"] == pytest.approx(0.5)
    assert summary["rejections"][0]["demo"] == "demo_1"

    # 2. Combined RGB + visual tracker sharing a single Renderer during replay_file.
    # VisualValidityTracker uses MuJoCo's segmentation API, so the shared renderer
    # is a classic mujoco.Renderer, passed to CameraRecorder as a duck-typed object.
    shared_renderer = mujoco.Renderer(built[0], 64, 64)
    recorder = CameraRecorder(built[0], ("front_cam",), 64, 64, renderer=shared_renderer)
    tracker = VisualValidityTracker(built[0], config, renderer=shared_renderer)
    try:
        arrays, report, _ = replay_file(
            task,
            built,
            hdf5_path,
            "demo_0",
            render=compose_renders(recorder, tracker),
        )
        frames = recorder.take()
        vis_result = evaluate_episode_visibility(
            tracker.take(), config, control_dt=task.control_dt, phase_names=arrays["phase_name"]
        )
    finally:
        tracker.close()
        recorder.close()

    assert report["max_error"] == 0.0
    assert frames["front_cam"].shape == (5, 64, 64, 3)
    assert vis_result.passed


def test_image_size_validation_and_external_renderer_size_mismatch():
    model = _build_scene()
    bad_cfg = VisualCheckConfig(
        targets=(VisualTarget(name="obj", bodies=("target_obj",)),),
        cameras=("front_cam",),
        image_size=(0, 64),
    )
    with pytest.raises(ValueError, match="image_size must be positive"):
        VisualValidityTracker(model, bad_cfg)

    cfg = VisualCheckConfig(
        targets=(VisualTarget(name="obj", bodies=("target_obj",)),),
        cameras=("front_cam",),
        image_size=(96, 96),
    )
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    renderer = mujoco.Renderer(model, 64, 64)
    tracker = VisualValidityTracker(model, cfg, renderer=renderer)
    try:
        with pytest.raises(ValueError, match="renderer output size"):
            tracker(model, data, 0)
    finally:
        tracker.close()
        renderer.close()


def test_bytes_phase_names_and_abnormal_primary_occluder():
    records = [
        {
            "step": i,
            "time_s": i * 0.02,
            "eef_contact": {"obj": False},
            "cameras": {
                "cam_a": {
                    "arm_frame_occupancy": 0.0,
                    "targets": {
                        "obj": {
                            "px_visib": 0,
                            "px_amodal": 100,
                            "visib_fract": 0.0,
                            "occluder": "arm_body" if i >= 4 else "eef",
                            "used_amodal": True,
                        }
                    },
                },
                "cam_b": {
                    "arm_frame_occupancy": 0.0,
                    "targets": {
                        "obj": {
                            "px_visib": 0,
                            "px_amodal": 100,
                            "visib_fract": 0.0,
                            "occluder": "arm_body",
                            "used_amodal": True,
                        }
                    },
                },
            },
        }
        for i in range(6)
    ]
    cfg = VisualCheckConfig(
        targets=(VisualTarget(name="obj", bodies=("target_obj",)),),
        cameras=("cam_a", "cam_b"),
        eef_exempt_phases=("grasp",),
        exempt_eef_on_contact=False,
        max_abnormal_invisible_duration_s=0.02,
    )
    phases = np.array([b"grasp"] * 4 + [b"lift"] * 2, dtype="S")
    res = evaluate_episode_visibility(records, cfg, control_dt=0.02, phase_names=phases)
    assert not res.passed
    # First 4 frames should pick cam_a (exempt eef) over cam_b (arm_body),
    # leaving only the last 2 frames abnormal with primary_occluder == "arm_body".
    assert res.values["obj_max_abnormal_invisible_duration_s"] == pytest.approx(2 * 0.02)
    assert res.diagnostics["targets"]["obj"]["union"]["primary_occluder"] == "arm_body"

    # When both views are visible, exemption must NOT let a 0.20 eef view beat a 1.0 clear view.
    both_vis = [
        {
            "step": 0,
            "time_s": 0.0,
            "eef_contact": {"obj": True},
            "cameras": {
                "cam_a": {
                    "arm_frame_occupancy": 0.0,
                    "targets": {
                        "obj": {
                            "px_visib": 20,
                            "px_amodal": 100,
                            "visib_fract": 0.20,
                            "occluder": "eef",
                            "used_amodal": True,
                        }
                    },
                },
                "cam_b": {
                    "arm_frame_occupancy": 0.0,
                    "targets": {
                        "obj": {
                            "px_visib": 100,
                            "px_amodal": 100,
                            "visib_fract": 1.0,
                            "occluder": "none",
                            "used_amodal": False,
                        }
                    },
                },
            },
        }
    ]
    res_vis = evaluate_episode_visibility(both_vis, cfg, control_dt=0.02, phase_names=["grasp"])
    assert res_vis.passed
    assert res_vis.values["obj_mean_visib_fract"] == pytest.approx(1.0)


def test_orthographic_ray_probe_uses_parallel_rays():
    # Place an orthographic camera looking along +Y, target at x=0.5, and an arm blocker
    # directly in front of x=0.5 (at y=-0.3) so parallel rays hit arm_body, whereas
    # converging rays from cam_pos=(0,-1,0.5) would miss the small blocker at x=0.5!
    xml = """
    <mujoco>
      <worldbody>
        <camera name="ortho_cam" pos="0 -1.0 0.5" xyaxes="1 0 0 0 0 1" projection="orthographic" fovy="1.5"/>
        <body name="arm_root" pos="0.5 -0.3 0.5">
          <geom name="arm_small" type="box" size="0.06 0.02 0.06"/>
        </body>
        <body name="target_obj" pos="0.5 0.0 0.5">
          <geom name="target_box" type="box" size="0.05 0.05 0.05"/>
        </body>
      </worldbody>
    </mujoco>
    """
    model = mujoco.MjModel.from_xml_string(xml)
    cfg = VisualCheckConfig(
        targets=(VisualTarget(name="obj", bodies=("target_obj",)),),
        cameras=("ortho_cam",),
        image_size=(64, 64),
        arm_bodies=("arm_root",),
    )
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    tracker = VisualValidityTracker(model, cfg)
    try:
        tracker(model, data, 0)
        recs = tracker.take()
    finally:
        tracker.close()
    assert recs[0]["cameras"]["ortho_cam"]["targets"]["obj"]["occluder"] == "arm_body"


def test_frustum_orthographic_and_exact_plane_margin():
    from visual_checks import _frustum_status, _target_in_eef_contact

    cam_pos = np.zeros(3)
    cam_rot = np.eye(3)
    # Orthographic camera never skips amodal via perspective frustum bounds.
    assert _frustum_status(
        cam_pos, cam_rot, 50.0, 100, 100, np.array([5.0, 0.0, -1.0]), 0.1, orthographic=True
    ) == (False, False)

    # Sphere at depth=1, fovy=90 (tan_y=tan_x=1, hypot=sqrt(2)), radius=0.1:
    # center x=1.12 is beyond lim_x+r (1.10) but still intersects plane since
    # lim_x + r*sqrt(2) ~= 1.1414 -> must NOT be classified completely_outside.
    outside, inside = _frustum_status(
        cam_pos, cam_rot, 90.0, 100, 100, np.array([1.12, 0.0, -1.0]), 0.1
    )
    assert (outside, inside) == (False, False)

    # Non-touching margin contact (dist > 1e-4) must not trigger eef exemption.
    class _Contact:
        def __init__(self, g1, g2, dist):
            self.geom1, self.geom2, self.dist = g1, g2, dist

    class _Data:
        def __init__(self, contacts):
            self.contact = contacts
            self.ncon = len(contacts)

    assert not _target_in_eef_contact(_Data([_Contact(1, 2, 0.005)]), frozenset({1}), frozenset({2}))
    assert _target_in_eef_contact(_Data([_Contact(1, 2, 0.0)]), frozenset({1}), frozenset({2}))


def test_verify_dataset_visibility_isolates_replay_error(tmp_path):
    import h5py

    def build():
        spec = mujoco.MjSpec.from_string(SCENE_XML)
        return spec.compile(), None, {"model_xml": spec.to_xml()}

    def initialize(model, robot, properties, seed):
        data = mujoco.MjData(model)
        data.qpos[:] = [1.5, 1.5, 0.0]
        data.ctrl[:] = data.qpos[:]
        mujoco.mj_forward(model, data)
        return data, {"seed": seed}

    def expert(model, data, robot, properties, scene):
        for _ in range(4):
            yield ExpertStep(name="hold", ctrl=np.array([1.5, 1.5, 0.0]))

    def state(model, data, robot):
        return {"qpos": data.qpos.copy(), "qvel": data.qvel.copy(), "time_s": data.time}

    task = Task(
        name="synthetic-replay-err",
        instruction="observe the green sphere",
        control_dt=0.02,
        build=build,
        initialize=initialize,
        expert=expert,
        state=state,
        cameras=("front_cam",),
        asset_revisions={"synthetic": "v1"},
    )
    built = task.build()
    hdf5_path = tmp_path / "demos_err.hdf5"
    collect_dataset(task, [0, 1], hdf5_path, build_result=built)
    # Tamper demo_0's state at step 2 so replay_file fails mid-episode.
    with h5py.File(hdf5_path, "r+") as f:
        f["data/demo_0/states"][2] += 1.0

    config = VisualCheckConfig(
        targets=(VisualTarget(name="obj", bodies=("target_obj",)),),
        cameras=("front_cam",),
        image_size=(64, 64),
        arm_bodies=("arm_root",),
    )
    summary = verify_dataset_visibility(task, built, hdf5_path, config)
    assert summary["episodes"] == 2
    assert summary["accepted"] == 1
    assert summary["rejected"] == 1
    assert summary["rejections"][0]["demo"] == "demo_0"
    assert summary["rejections"][0]["reason"].startswith("replay_error:")
    # demo_1 must have exactly 4 frames (no leaked partial frames from demo_0).
    demo1 = [e for e in summary["episodes_summary"] if e["demo"] == "demo_1"][0]
    assert demo1["passed"]
    assert demo1["values"]["num_frames"] == 4.0
