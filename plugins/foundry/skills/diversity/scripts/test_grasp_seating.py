"""Offline MuJoCo unit tests for approach-axis 1D grasp depth seating."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import mujoco
import numpy as np

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))

import grasp_seating as gs  # noqa: E402


def _make_pose(pos, R=None, dtype=np.float32) -> np.ndarray:
    T = np.eye(4, dtype=dtype)
    if R is not None:
        T[:3, :3] = np.asarray(R, dtype=dtype)
    T[:3, 3] = np.asarray(pos, dtype=dtype)
    return T


def _build_synthetic_scene(
    *,
    reversed_polarity: bool = False,
    start_closed: bool = False,
    add_blocker_behind: bool = False,
    add_mocap_blocker: bool = False,
    tcp_on_child_body: bool = False,
    add_coupled_passive_joint: bool = False,
):
    """Minimal 6-DOF gantry arm + parallel jaw + target cylinder in MuJoCo.

    TCP sits at z=0 in palm frame; fingertips extend to +0.011 m along local +Z
    and the palm base sits at -0.070 m, matching AIRBOT G2 contact extents
    without requiring external robot assets.
    """
    j_range = "0 0.045"
    if reversed_polarity:
        left_axis, right_axis = "-1 0 0", "1 0 0"
        left_x, right_x = 0.050, -0.050
        open_q, closed_q = 0.0, 0.045
    else:
        left_axis, right_axis = "1 0 0", "-1 0 0"
        left_x, right_x = 0.005, -0.005
        open_q, closed_q = 0.045, 0.0

    blocker_xml = (
        '<geom name="blocker" type="box" pos="0.30 0.0 0.062" '
        'size="0.10 0.10 0.010" contype="1" conaffinity="1"/>'
        if add_blocker_behind
        else ""
    )
    mocap_xml = (
        '<body name="mocap_blocker" mocap="true" pos="0.30 0.0 0.000">'
        '  <geom name="mocap_box" type="box" size="0.10 0.10 0.010" contype="1" conaffinity="1"/>'
        "</body>"
        if add_mocap_blocker
        else ""
    )
    tcp_xml = (
        '<body name="tcp_child" pos="0 0 0"><inertial pos="0 0 0" mass="1e-3" '
        'diaginertia="1e-6 1e-6 1e-6"/><site name="tcp" pos="0 0 0" size="0.004"/></body>'
        if tcp_on_child_body
        else '<site name="tcp" pos="0 0 0" size="0.004"/>'
    )
    passive_xml = (
        '<body name="passive_link" pos="0 0 0">'
        '  <inertial pos="0 0 0" mass="1e-3" diaginertia="1e-6 1e-6 1e-6"/>'
        '  <joint name="passive_j" type="hinge" axis="0 1 0" range="-1 1"/>'
        "</body>"
        if add_coupled_passive_joint
        else ""
    )
    eq_xml = (
        '<equality><joint joint1="passive_j" joint2="left_fj"/></equality>'
        if add_coupled_passive_joint
        else ""
    )

    xml = f"""
    <mujoco model="seating_test">
      <compiler angle="radian"/>
      <worldbody>
        <geom name="table" type="plane" pos="0 0 0" size="1 1 0.05" contype="1" conaffinity="1"/>
        {blocker_xml}
        {mocap_xml}
        <body name="arm_base" pos="0 0 0">
          <body name="palm" pos="0 0 0">
            <joint name="jx" type="slide" axis="1 0 0" range="-1 1"/>
            <joint name="jy" type="slide" axis="0 1 0" range="-1 1"/>
            <joint name="jz" type="slide" axis="0 0 1" range="-0.5 1"/>
            <joint name="jrx" type="hinge" axis="1 0 0" range="-3.5 3.5"/>
            <joint name="jry" type="hinge" axis="0 1 0" range="-3.5 3.5"/>
            <joint name="jrz" type="hinge" axis="0 0 1" range="-3.5 3.5"/>
            {tcp_xml}
            <geom name="palm_geom" type="box" pos="0 0 -0.070"
                  size="0.030 0.015 0.008" contype="1" conaffinity="1"/>
            <body name="left_finger" pos="{left_x} 0 0">
              <joint name="left_fj" type="slide" axis="{left_axis}" range="{j_range}"/>
              <geom name="left_pad" type="box" pos="0 0 -0.025"
                    size="0.004 0.010 0.036" contype="1" conaffinity="1"/>
              {passive_xml}
            </body>
            <body name="right_finger" pos="{right_x} 0 0">
              <joint name="right_fj" type="slide" axis="{right_axis}" range="{j_range}"/>
              <geom name="right_pad" type="box" pos="0 0 -0.025"
                    size="0.004 0.010 0.036" contype="1" conaffinity="1"/>
            </body>
          </body>
        </body>
        <body name="target" pos="0.30 0.0 0.080">
          <freejoint name="target_free"/>
          <geom name="target_cyl" type="cylinder" size="0.020 0.050" mass="0.1"
                contype="1" conaffinity="1"/>
        </body>
      </worldbody>
      {eq_xml}
    </mujoco>
    """
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    arm = _SyntheticArm(model)
    init_finger = closed_q if start_closed else open_q
    data.qpos[arm.q] = [0.30, 0.0, 0.30, np.pi, 0.0, 0.0]
    data.qpos[arm.finger_q] = [init_finger, init_finger]
    mujoco.mj_forward(model, data)
    return model, data, arm, open_q, closed_q


class _SyntheticArm:
    """Minimal Arm adapter matching foundry's airbot/xarm Arm interface."""

    def __init__(self, model: mujoco.MjModel):
        self.model = model
        joints = [model.joint(name).id for name in ("jx", "jy", "jz", "jrx", "jry", "jrz")]
        self.q = model.jnt_qposadr[joints]
        self.v = model.jnt_dofadr[joints]
        self.finger_q = np.array(
            [model.jnt_qposadr[model.joint(n).id] for n in ("left_fj", "right_fj")]
        )
        self.tcp = model.site("tcp").id
        self.pads = [[model.geom("left_pad").id], [model.geom("right_pad").id]]
        self.limits = model.jnt_range[joints].copy()
        self._scratch = mujoco.MjData(model)

    def ik(self, position, rotation, start):
        d = self._scratch
        d.qpos[:] = start
        jacp = np.zeros((3, self.model.nv))
        jacr = np.zeros((3, self.model.nv))
        tq = np.zeros(4)
        mujoco.mju_mat2Quat(tq, np.asarray(rotation, dtype=np.float64).ravel())
        for _ in range(100):
            mujoco.mj_kinematics(self.model, d)
            mujoco.mj_comPos(self.model, d)
            cq, loc = np.zeros(4), np.zeros(3)
            mujoco.mju_mat2Quat(cq, d.site_xmat[self.tcp])
            mujoco.mju_subQuat(loc, tq, cq)
            orient = d.site_xmat[self.tcp].reshape(3, 3) @ loc
            res = np.r_[position - d.site_xpos[self.tcp], orient]
            if np.linalg.norm(res) < 1e-6:
                break
            mujoco.mj_jacSite(self.model, d, jacp, jacr, self.tcp)
            jac = np.vstack((jacp[:, self.v], jacr[:, self.v]))
            dq = jac.T @ np.linalg.solve(jac @ jac.T + 1e-5 * np.eye(6), res)
            d.qpos[self.q] = np.clip(
                d.qpos[self.q] + np.clip(dq, -0.25, 0.25),
                self.limits[:, 0],
                self.limits[:, 1],
            )
        return d.qpos[self.q].copy(), float(np.linalg.norm(res))


class GraspSeatingTests(unittest.TestCase):
    def test_gripper_base_to_tcp_preserves_rotation(self) -> None:
        R = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]], dtype=np.float32)
        base = np.stack([_make_pose([0.1, 0.2, 0.3], R)])
        tcp = gs.gripper_base_to_tcp(base, 0.145)
        self.assertTrue(np.array_equal(tcp[0, :3, :3], base[0, :3, :3]))
        np.testing.assert_allclose(tcp[0, :3, 3], [0.245, 0.2, 0.3], atol=1e-6)
        with self.assertRaises(ValueError):
            gs.gripper_base_to_tcp(np.eye(4), 0.145)
        with self.assertRaises(TypeError):
            gs.gripper_base_to_tcp(np.eye(4, dtype=np.int32)[None], 0.145)

    def test_seats_shallow_grasp_deeper_and_locks_rotation(self) -> None:
        model, data, arm, _, _ = _build_synthetic_scene()
        qpos_before = data.qpos.copy()
        R_top = np.diag([1.0, -1.0, -1.0]).astype(np.float32)
        shallow_pose = _make_pose([0.30, 0.0, 0.096], R_top)
        res = gs.seat_and_filter_grasps(
            model, data, arm, "target",
            np.stack([shallow_pose]), np.array([0.95], dtype=np.float32),
            min_survivors_before_topup=1,
        )
        np.testing.assert_array_equal(data.qpos, qpos_before)
        self.assertEqual(res.mode, "seated_filtered")
        self.assertEqual(len(res.poses), 1)
        self.assertTrue(np.array_equal(res.poses[0, :3, :3], shallow_pose[:3, :3]))
        self.assertGreater(res.seat_deltas_m[0], 0.015)
        self.assertLessEqual(res.pad_z_m[0], gs.DEFAULT_GATE_PAD_Z_M)
        self.assertLess(res.poses[0, 2, 3], shallow_pose[2, 3] - 0.015)

    def test_closed_start_matches_open_start_exactly(self) -> None:
        R_top = np.diag([1.0, -1.0, -1.0]).astype(np.float32)
        poses = np.stack([_make_pose([0.30, 0.0, 0.096], R_top)])
        scores = np.array([0.9], dtype=np.float32)

        m_open, d_open, arm_open, _, _ = _build_synthetic_scene(start_closed=False)
        m_closed, d_closed, arm_closed, _, _ = _build_synthetic_scene(start_closed=True)
        q_closed_before = d_closed.qpos.copy()

        r_open = gs.seat_and_filter_grasps(
            m_open, d_open, arm_open, "target", poses, scores, min_survivors_before_topup=1
        )
        r_closed = gs.seat_and_filter_grasps(
            m_closed, d_closed, arm_closed, "target", poses, scores, min_survivors_before_topup=1
        )
        np.testing.assert_array_equal(d_closed.qpos, q_closed_before)
        self.assertEqual(r_closed.mode, r_open.mode)
        np.testing.assert_array_equal(r_closed.poses, r_open.poses)
        np.testing.assert_allclose(r_closed.seat_deltas_m, r_open.seat_deltas_m, atol=1e-9)
        np.testing.assert_allclose(r_closed.pad_z_m, r_open.pad_z_m, atol=1e-9)

    def test_score_order_cap_and_zero_direction_bias(self) -> None:
        model, data, arm, _, _ = _build_synthetic_scene()
        R_top = np.diag([1.0, -1.0, -1.0]).astype(np.float32)
        R_side = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
        poses = np.stack([
            _make_pose([0.30, 0.0, 0.095], R_top),
            _make_pose([0.285, 0.0, 0.080], R_side),
            _make_pose([0.30, 0.0, 0.092], R_top),
        ])
        scores = np.array([0.40, 0.95, 0.70], dtype=np.float32)
        res = gs.seat_and_filter_grasps(
            model, data, arm, "target", poses, scores,
            cap=2, min_survivors_before_topup=1,
        )
        self.assertEqual(res.mode, "seated_filtered")
        self.assertEqual(res.original_indices.tolist(), [1, 2])
        np.testing.assert_allclose(res.scores, [0.95, 0.70], atol=1e-6)
        self.assertTrue(np.array_equal(res.poses[0, :3, :3], R_side))

    def test_reversed_finger_polarity_auto_inferred_even_when_closed(self) -> None:
        model, data, arm, _, _ = _build_synthetic_scene(reversed_polarity=True, start_closed=True)
        R_top = np.diag([1.0, -1.0, -1.0]).astype(np.float32)
        pose = _make_pose([0.30, 0.0, 0.096], R_top)
        res = gs.seat_and_filter_grasps(
            model, data, arm, "target",
            np.stack([pose]), np.array([0.9], dtype=np.float32),
            min_survivors_before_topup=1,
        )
        self.assertEqual(res.mode, "seated_filtered")
        self.assertEqual(len(res.poses), 1)
        self.assertGreater(res.seat_deltas_m[0], 0.015)

    def test_tcp_on_child_body_finds_palm_via_lca(self) -> None:
        model, data, arm, _, _ = _build_synthetic_scene(tcp_on_child_body=True)
        R_top = np.diag([1.0, -1.0, -1.0]).astype(np.float32)
        pose = _make_pose([0.30, 0.0, 0.096], R_top)
        res = gs.seat_and_filter_grasps(
            model, data, arm, "target",
            np.stack([pose]), np.array([0.9], dtype=np.float32),
            min_survivors_before_topup=1,
        )
        self.assertEqual(res.mode, "seated_filtered")
        self.assertGreater(res.seat_deltas_m[0], 0.015)

    def test_rejects_shallow_pad_z_falls_back(self) -> None:
        model, data, arm, _, _ = _build_synthetic_scene()
        R_top = np.diag([1.0, -1.0, -1.0]).astype(np.float32)
        barely_tip = _make_pose([0.30, 0.0, 0.138], R_top)
        res = gs.seat_and_filter_grasps(
            model, data, arm, "target",
            np.stack([barely_tip]), np.array([0.8], dtype=np.float32),
            max_advance_m=0.0,
            min_survivors_before_topup=1,
        )
        self.assertEqual(res.mode, "fallback_unseated")
        self.assertEqual(res.rejected_counts.get("seat:shallow_pad_z"), 1)
        self.assertEqual(len(res.poses), 1)
        self.assertTrue(np.isnan(res.pad_z_m[0]))

    def test_rejects_invalid_and_unilateral_poses(self) -> None:
        model, data, arm, _, _ = _build_synthetic_scene()
        R_top = np.diag([1.0, -1.0, -1.0]).astype(np.float32)
        bad_rot = _make_pose([0.30, 0.0, 0.090], np.zeros((3, 3), dtype=np.float32))
        unreachable = _make_pose([5.0, 0.0, 0.090], R_top)
        off_center = _make_pose([0.30, 0.15, 0.090], R_top)
        res = gs.seat_and_filter_grasps(
            model, data, arm, "target",
            np.stack([bad_rot, unreachable, off_center]),
            np.array([0.9, 0.8, 0.7], dtype=np.float32),
            min_survivors_before_topup=1,
        )
        self.assertEqual(res.rejected_counts.get("base:invalid"), 1)
        self.assertEqual(res.rejected_counts.get("base:ik"), 1)
        self.assertEqual(res.rejected_counts.get("seat:close_not_bilateral"), 1)
        self.assertEqual(res.mode, "fallback_unseated")
        self.assertEqual(res.original_indices.tolist(), [2])

    def test_stops_before_env_collision_margin(self) -> None:
        model, data, arm, _, _ = _build_synthetic_scene(add_blocker_behind=True)
        R_top = np.diag([1.0, -1.0, -1.0]).astype(np.float32)
        shallow_pose = _make_pose([0.30, 0.0, 0.096], R_top)
        res = gs.seat_and_filter_grasps(
            model, data, arm, "target",
            np.stack([shallow_pose]), np.array([0.9], dtype=np.float32),
            min_survivors_before_topup=1,
        )
        self.assertEqual(res.mode, "seated_filtered")
        self.assertGreaterEqual(res.poses[0, 2, 3], 0.0849)
        self.assertGreater(res.seat_deltas_m[0], 0.004)
        self.assertLess(res.seat_deltas_m[0], 0.016)

    def test_mocap_obstacle_is_respected(self) -> None:
        model, data, arm, _, _ = _build_synthetic_scene(add_mocap_blocker=True)
        # Move mocap obstacle up from z=0.000 to z=0.062 (top at z=0.072) in data only.
        mid = model.body("mocap_blocker").mocapid[0]
        data.mocap_pos[mid] = [0.30, 0.0, 0.062]
        mujoco.mj_forward(model, data)
        R_top = np.diag([1.0, -1.0, -1.0]).astype(np.float32)
        shallow_pose = _make_pose([0.30, 0.0, 0.096], R_top)
        res = gs.seat_and_filter_grasps(
            model, data, arm, "target",
            np.stack([shallow_pose]), np.array([0.9], dtype=np.float32),
            min_survivors_before_topup=1,
        )
        self.assertEqual(res.mode, "seated_filtered")
        self.assertGreaterEqual(res.poses[0, 2, 3], 0.0849)
        self.assertLess(res.seat_deltas_m[0], 0.016)

    def test_rejects_coupled_linkage_gripper(self) -> None:
        model, data, arm, _, _ = _build_synthetic_scene(add_coupled_passive_joint=True)
        R_top = np.diag([1.0, -1.0, -1.0]).astype(np.float32)
        pose = _make_pose([0.30, 0.0, 0.096], R_top)
        with self.assertRaises(NotImplementedError):
            gs.seat_and_filter_grasps(
                model, data, arm, "target",
                np.stack([pose]), np.array([0.9], dtype=np.float32),
            )

    def test_rejects_bad_dtypes_and_params(self) -> None:
        model, data, arm, _, _ = _build_synthetic_scene()
        R_top = np.diag([1.0, -1.0, -1.0]).astype(np.float32)
        pose = np.stack([_make_pose([0.30, 0.0, 0.096], R_top)])
        score = np.array([0.9], dtype=np.float32)
        with self.assertRaises(TypeError):
            gs.seat_and_filter_grasps(
                model, data, arm, "target", np.eye(4, dtype=np.int32)[None], score
            )
        with self.assertRaises(ValueError):
            gs.seat_and_filter_grasps(
                model, data, arm, "target", pose, score, max_advance_m=-0.01
            )
        with self.assertRaises(ValueError):
            gs.seat_and_filter_grasps(
                model, data, arm, "target", pose, score, finger_open_q=np.array([0.04, 0.04])
            )

    def test_airbot_play_g2_integration(self) -> None:
        airbot_scripts = _HERE.parents[1] / "airbot-play-g2" / "scripts"
        if str(airbot_scripts) not in sys.path:
            sys.path.insert(0, str(airbot_scripts))
        try:
            import grasp_probe  # type: ignore[import-not-found]
            from airbot_robot import Robot  # type: ignore[import-not-found]
            model = grasp_probe.build_model(variant="single")
        except (ImportError, FileNotFoundError) as exc:
            self.skipTest(f"airbot-play-g2 unavailable: {exc}")
        data = mujoco.MjData(model)
        robot = Robot(model)
        robot.initialize(data)
        R = robot.rotation.astype(np.float32)
        shallow = _make_pose([0.30, 0.0, 0.034], R)
        res = gs.seat_and_filter_grasps(
            model, data, robot.arm(), "cube",
            np.stack([shallow]), np.array([0.9], dtype=np.float32),
            finger_open_q=np.array([robot.open_ctrl / 2.0] * 2),
            finger_closed_q=np.array([0.0, 0.0]),
            min_survivors_before_topup=1,
        )
        self.assertEqual(res.mode, "seated_filtered")
        self.assertTrue(np.array_equal(res.poses[0, :3, :3], shallow[:3, :3]))
        self.assertGreater(res.seat_deltas_m[0], 0.0)


if __name__ == "__main__":
    unittest.main()
