"""Offline tests for the diversity graspgenx wrapper (fake ZMQ server).

No real GraspGenX service, GPU or model weights are needed.
"""

from __future__ import annotations

import socket
import sys
import threading
from collections.abc import Callable, Iterator
from pathlib import Path

import msgpack
import numpy as np
import pytest
import zmq

sys.path.insert(0, str(Path(__file__).resolve().parent))

import graspgenx as dgx


class _FakeServer:
    """In-process ZMQ REP server speaking the GraspGenX wire protocol."""

    def __init__(self, grasps: np.ndarray, confidences: np.ndarray) -> None:
        self._grasps = np.asarray(grasps, dtype=np.float32)
        self._confidences = np.asarray(confidences, dtype=np.float32)
        self.requests: list[dict] = []
        self._ctx = zmq.Context()
        self._sock = self._ctx.socket(zmq.REP)
        self._sock.setsockopt(zmq.LINGER, 0)
        self._sock.setsockopt(zmq.RCVTIMEO, 50)
        self.port = self._sock.bind_to_random_port("tcp://127.0.0.1")
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                raw = self._sock.recv()
            except zmq.Again:
                continue
            except zmq.ZMQError:
                break
            request = msgpack.unpackb(raw, raw=False)
            self.requests.append(request)
            action = request.get("action")
            if action == "health":
                reply = {"status": "ok"}
            elif action == "infer":
                reply = {
                    "grasps": self._grasps,
                    "confidences": self._confidences,
                    "gripper_name": request.get("gripper_name"),
                }
            else:
                reply = {"error": f"unknown action {action!r}"}
            self._sock.send(msgpack.packb(reply, use_bin_type=True))

    def close(self) -> None:
        self._stop.set()
        self._thread.join(timeout=2.0)
        self._sock.close(linger=0)
        self._ctx.term()


def _pose(
    xyz: tuple[float, float, float], rotation: np.ndarray | None = None
) -> np.ndarray:
    pose = np.eye(4, dtype=np.float64)
    if rotation is not None:
        pose[:3, :3] = rotation
    pose[:3, 3] = xyz
    return pose


def _rotation_x(angle: float) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)


def _rotation_z(angle: float) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def _tcp_pose(pose: np.ndarray, offset_m: float = 0.145) -> np.ndarray:
    expected = pose.copy()
    expected[:3, 3] += expected[:3, 2] * offset_m
    return expected


@pytest.fixture
def isolated_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    for key in ("GRASPGENX_HOST", "GRASPGENX_PORT"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    return tmp_path


@pytest.fixture
def fake_server(
    isolated_env: Path, monkeypatch: pytest.MonkeyPatch
) -> Iterator[Callable[[np.ndarray, np.ndarray], _FakeServer]]:
    servers: list[_FakeServer] = []

    def start(grasps: np.ndarray, confidences: np.ndarray) -> _FakeServer:
        server = _FakeServer(grasps, confidences)
        servers.append(server)
        monkeypatch.setenv("GRASPGENX_HOST", "127.0.0.1")
        monkeypatch.setenv("GRASPGENX_PORT", str(server.port))
        return server

    yield start
    for server in servers:
        server.close()


def test_tcp_offset_conversion(fake_server) -> None:
    identity = _pose((0.1, 0.2, 0.3))
    rotated = _pose((0.2, 0.3, 0.4), _rotation_x(np.pi / 2))
    fake_server([identity, rotated], [0.95, 0.90])

    poses, confidences = dgx.sample_tcp_grasp_poses(
        np.zeros((8, 3), dtype=np.float32),
        rng=np.random.default_rng(0),
        num=10,
        top_k=2,
        min_confidence=0.7,
        tcp_offset_m=0.145,
    )

    assert poses.shape == (2, 4, 4)
    assert poses.dtype == np.float64
    assert confidences.shape == (2,)
    expected_identity = _tcp_pose(identity)
    expected_rotated = _pose((0.2, 0.3 - 0.145, 0.4), _rotation_x(np.pi / 2))
    assert np.allclose(poses[np.argmax(confidences)], expected_identity)
    assert np.allclose(poses[np.argmin(confidences)], expected_rotated)
    assert np.allclose(poses[:, :3, :3], np.stack([identity[:3, :3], rotated[:3, :3]]))
    assert np.allclose(poses[:, 3, :], [0.0, 0.0, 0.0, 1.0])


def test_tcp_offset_custom_value(fake_server) -> None:
    grasp = _pose((0.0, 0.0, 0.2), _rotation_x(np.pi / 2))
    fake_server([grasp], [0.9])

    poses, _ = dgx.sample_tcp_grasp_poses(
        np.zeros((4, 3), dtype=np.float32),
        rng=np.random.default_rng(0),
        num=5,
        top_k=1,
        min_confidence=0.7,
        tcp_offset_m=0.05,
    )

    assert poses.shape == (1, 4, 4)
    assert np.allclose(poses[0], _pose((0.0, -0.05, 0.2), _rotation_x(np.pi / 2)))


def test_confidence_filter_and_top_k(fake_server) -> None:
    grasps = [_pose((0.05 * i, 0.0, 0.2)) for i in range(5)]
    confidences = [0.95, 0.80, 0.69, 0.72, 0.65]
    server = fake_server(grasps, confidences)
    point_cloud = np.zeros((8, 3), dtype=np.float32)

    poses, kept = dgx.sample_tcp_grasp_poses(
        point_cloud,
        rng=np.random.default_rng(1),
        num=25,
        top_k=2,
        min_confidence=0.7,
    )

    assert server.requests[-1]["action"] == "infer"
    assert server.requests[-1]["num_grasps"] == 25
    assert poses.shape == (2, 4, 4)
    assert kept.shape == (2,)
    assert np.all(kept >= 0.7)

    all_poses, all_conf = dgx.sample_tcp_grasp_poses(
        point_cloud,
        rng=np.random.default_rng(1),
        num=25,
        top_k=16,
        min_confidence=0.7,
    )
    assert all_poses.shape == (3, 4, 4)
    assert set(np.round(all_conf, 5)) == {0.72, 0.80, 0.95}

    empty_poses, empty_conf = dgx.sample_tcp_grasp_poses(
        point_cloud,
        rng=np.random.default_rng(1),
        num=25,
        top_k=0,
        min_confidence=0.7,
    )
    assert empty_poses.shape == (0, 4, 4)
    assert empty_conf.shape == (0,)


def test_no_candidate_above_threshold(fake_server) -> None:
    fake_server([_pose((0.1, 0.0, 0.2)), _pose((0.2, 0.0, 0.2))], [0.5, 0.69])

    poses, confidences = dgx.sample_tcp_grasp_poses(
        np.zeros((4, 3), dtype=np.float32),
        rng=np.random.default_rng(0),
        min_confidence=0.7,
    )

    assert poses.shape == (0, 4, 4)
    assert poses.dtype == np.float64
    assert confidences.shape == (0,)


def test_dedupe_keeps_highest_confidence(fake_server) -> None:
    base = _pose((0.1, 0.0, 0.2))
    near_duplicate = _pose((0.102, 0.0, 0.2), _rotation_z(0.02))
    same_position_rotated = _pose((0.1, 0.0, 0.2), _rotation_z(np.pi / 2))
    far_position = _pose((0.2, 0.0, 0.2))
    fake_server(
        [base, near_duplicate, same_position_rotated, far_position],
        [0.90, 0.95, 0.91, 0.92],
    )

    poses, confidences = dgx.sample_tcp_grasp_poses(
        np.zeros((4, 3), dtype=np.float32),
        rng=np.random.default_rng(3),
        num=10,
        top_k=16,
        min_confidence=0.7,
    )

    assert poses.shape == (3, 4, 4)
    assert set(np.round(confidences, 5)) == {0.91, 0.92, 0.95}
    assert not np.any(np.isclose(confidences, 0.90))
    duplicate_winner = poses[np.isclose(confidences, 0.95)]
    assert np.allclose(duplicate_winner, _tcp_pose(near_duplicate))


def test_selection_is_deterministic_and_diverse(fake_server) -> None:
    grasps = [_pose((float(i), 0.0, 0.2)) for i in range(10)]
    confidences = np.linspace(0.95, 0.86, 10)
    fake_server(grasps, confidences)
    point_cloud = np.zeros((4, 3), dtype=np.float32)

    poses_a, conf_a = dgx.sample_tcp_grasp_poses(
        point_cloud,
        rng=np.random.default_rng(7),
        num=100,
        top_k=4,
        min_confidence=0.7,
    )
    poses_b, conf_b = dgx.sample_tcp_grasp_poses(
        point_cloud,
        rng=np.random.default_rng(7),
        num=100,
        top_k=4,
        min_confidence=0.7,
    )

    assert poses_a.shape == (4, 4, 4)
    assert conf_a.shape == (4,)
    assert np.array_equal(poses_a, poses_b)
    assert np.array_equal(conf_a, conf_b)

    xs = np.sort(poses_a[:, 0, 3])
    assert np.min(np.diff(xs)) >= 2.0


def test_unconfigured_degrades_without_raising(isolated_env: Path) -> None:
    result = dgx.status()
    assert result.configured is False
    assert result.reachable is False
    assert "GRASPGENX_HOST" in result.message
    assert dgx.available() is False

    poses, confidences = dgx.sample_tcp_grasp_poses(
        np.zeros((4, 3), dtype=np.float32),
        rng=np.random.default_rng(0),
    )
    assert poses.shape == (0, 4, 4)
    assert poses.dtype == np.float64
    assert confidences.shape == (0,)
    assert confidences.dtype == np.float64


def test_unreachable_degrades_without_raising(
    isolated_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        closed_port = sock.getsockname()[1]
    monkeypatch.setenv("GRASPGENX_HOST", "127.0.0.1")
    monkeypatch.setenv("GRASPGENX_PORT", str(closed_port))
    monkeypatch.setattr(dgx, "DEFAULT_INFER_TIMEOUT_MS", 100)

    result = dgx.status(timeout_ms=100)
    assert result.configured is True
    assert result.reachable is False
    assert "unreachable" in result.message
    assert dgx.available(timeout_ms=100) is False

    poses, confidences = dgx.sample_tcp_grasp_poses(
        np.zeros((4, 3), dtype=np.float32),
        rng=np.random.default_rng(0),
    )
    assert poses.shape == (0, 4, 4)
    assert poses.dtype == np.float64
    assert confidences.shape == (0,)


def test_infer_tcp_grasp_poses_returns_all_sorted_in_tcp_frame(fake_server) -> None:
    first = _pose((0.1, 0.0, 0.2))
    second = _pose((0.2, 0.0, 0.2), _rotation_x(np.pi / 2))
    server = fake_server([first, second], [0.6, 0.9])

    poses, confidences = dgx.infer_tcp_grasp_poses(
        np.zeros((4, 3), dtype=np.float32),
        "airbot_g2",
        num=100,
        tcp_offset_m=0.145,
    )

    request = server.requests[-1]
    assert request["action"] == "infer"
    assert request["num_grasps"] == 100
    assert request["topk_num_grasps"] == 100  # never a buggy small top-k
    assert poses.shape == (2, 4, 4) and poses.dtype == np.float64
    assert confidences.tolist() == pytest.approx([0.9, 0.6])
    assert np.allclose(poses[0], _pose((0.2, -0.145, 0.2), _rotation_x(np.pi / 2)))
    assert np.allclose(poses[1], _tcp_pose(first))

    top, top_conf = dgx.infer_tcp_grasp_poses(
        np.zeros((4, 3), dtype=np.float32), num=100, top_k=1
    )
    assert top.shape == (1, 4, 4)
    assert top_conf.tolist() == pytest.approx([0.9])
    assert np.allclose(top[0], poses[0])


def test_infer_tcp_grasp_poses_raises_on_unconfigured(isolated_env: Path) -> None:
    with pytest.raises(dgx.GraspGenXError):
        dgx.infer_tcp_grasp_poses(np.zeros((4, 3), dtype=np.float32))
    with pytest.raises(ValueError):
        dgx.infer_tcp_grasp_poses(np.zeros((4, 3), dtype=np.float32), num=0)
    with pytest.raises(ValueError):
        dgx.infer_tcp_grasp_poses(np.zeros((4, 3), dtype=np.float32), top_k=-1)


def test_infer_tcp_grasp_poses_raises_when_unreachable(
    isolated_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        closed_port = sock.getsockname()[1]
    monkeypatch.setenv("GRASPGENX_HOST", "127.0.0.1")
    monkeypatch.setenv("GRASPGENX_PORT", str(closed_port))
    with pytest.raises(dgx.GraspGenXError):
        dgx.infer_tcp_grasp_poses(np.zeros((4, 3), dtype=np.float32), timeout_ms=100)


def test_pregrasp_pose_retreats_along_negative_approach() -> None:
    top_down = _pose((0.3, 0.1, 0.2), np.diag([-1.0, 1.0, -1.0]))
    pre = dgx.pregrasp_pose(top_down, offset_m=0.10)
    assert np.allclose(pre[:3, 3], [0.3, 0.1, 0.3])
    assert np.allclose(pre[:3, :3], top_down[:3, :3])
    assert np.allclose(pre[3], [0.0, 0.0, 0.0, 1.0])
    with pytest.raises(ValueError):
        dgx.pregrasp_pose(np.eye(3))


def test_pose_features_and_filter_mask_geometry() -> None:
    can_pos = np.array([0.3, 0.1, 0.06])
    top_rotation = np.diag([-1.0, 1.0, -1.0])  # approach = world -Z
    top = _pose((0.3, 0.1, 0.08), top_rotation)
    side_rotation = np.array(
        [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
    )  # approach = world +X, closing +Y
    side = _pose((0.35, 0.1, 0.06), side_rotation)
    features = dgx.pose_features(np.stack([top, side]), can_pos, can_yaw_rad=np.pi / 2)

    assert features["pitch_deg"][0] == pytest.approx(90.0)
    assert features["pitch_deg"][1] == pytest.approx(0.0)
    assert features["toward"][0] == pytest.approx(1.0)
    assert features["toward"][1] == pytest.approx(-1.0)
    assert features["radial_m"][0] == pytest.approx(0.0, abs=1e-12)
    assert features["radial_m"][1] == pytest.approx(0.05)
    assert features["zrel_m"][0] == pytest.approx(0.02)
    assert features["closing_x_z"][0] == pytest.approx(0.0)
    assert features["closing_x_z"][1] == pytest.approx(0.0)

    mask = dgx.pose_filter_mask(
        features,
        min_pitch_deg=80.0,
        min_toward=0.3,
        max_radial_m=0.03,
        max_abs_zrel_m=0.065,
    )
    assert mask.tolist() == [True, False]

    synthetic = {
        "pitch_deg": np.array([90.0, 79.9, 90.0, 90.0, 90.0, 90.0]),
        "toward": np.array([0.5, 0.5, 0.3, 0.5, 0.5, 0.5]),
        "radial_m": np.array([0.01, 0.01, 0.01, 0.031, 0.01, 0.01]),
        "zrel_m": np.array([0.0, 0.0, 0.0, 0.0, -0.066, 0.0]),
        "closing_x_z": np.array([0.2, 0.2, 0.2, 0.2, 0.2, 0.51]),
    }
    assert dgx.pose_filter_mask(synthetic).tolist() == [
        True, False, False, False, False, False
    ]
    with pytest.raises(ValueError):
        dgx.pose_filter_mask({"pitch_deg": np.zeros(1)})


def test_rotation_quaternion_roundtrip_and_slerp() -> None:
    r_a = _rotation_x(0.3)
    r_b = _rotation_z(1.1) @ _rotation_x(-0.4)
    q = dgx.rotation_to_quaternion(r_b)
    assert q.shape == (4,)
    assert np.linalg.norm(q) == pytest.approx(1.0)
    assert np.allclose(dgx.quaternion_to_rotation(q), r_b)
    assert np.allclose(dgx.slerp_rotation(r_a, r_b, 0.0), r_a)
    assert np.allclose(dgx.slerp_rotation(r_a, r_b, 1.0), r_b)
    midpoint = dgx.slerp_rotation(r_a, r_b, 0.5)
    assert np.allclose(midpoint.T @ midpoint, np.eye(3))
    assert np.linalg.det(midpoint) == pytest.approx(1.0)
    assert np.allclose(dgx.slerp_rotation(r_a, r_a, 0.5), r_a)
    # Slerp uses the shortest arc (q and -q are the same rotation).
    half_turn = _rotation_x(np.pi)
    assert np.allclose(dgx.slerp_rotation(np.eye(3), half_turn, 0.5), _rotation_x(np.pi / 2))
    with pytest.raises(ValueError):
        dgx.rotation_to_quaternion(np.eye(2))


def test_sample_surface_points_area_weighted_and_valid() -> None:
    # Triangle 1 in z=0 has area 2; triangle 2 in z=1 has area 0.02.
    vertices = np.array(
        [
            [0.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [0.0, 2.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.2, 0.0, 1.0],
            [0.0, 0.2, 1.0],
        ]
    )
    faces = np.array([[0, 1, 2], [3, 4, 5]])
    points = dgx.sample_surface_points(
        vertices, faces, 10000, np.random.default_rng(123)
    )
    assert points.shape == (10000, 3)
    on_second = points[:, 2] > 0.5
    fraction = float(on_second.mean())
    expected = 0.02 / 2.02
    assert abs(fraction - expected) < 0.01
    first = points[~on_second]
    assert np.all(first[:, 0] >= 0.0) and np.all(first[:, 1] >= 0.0)
    assert np.all(first[:, 0] + first[:, 1] <= 2.0 + 1e-9)
    assert np.allclose(first[:, 2], 0.0)
    # Deterministic for a fixed rng seed.
    again = dgx.sample_surface_points(
        vertices, faces, 10000, np.random.default_rng(123)
    )
    assert np.array_equal(points, again)
    with pytest.raises(ValueError):
        dgx.sample_surface_points(vertices, faces, 0, np.random.default_rng(0))
    with pytest.raises(ValueError):
        dgx.sample_surface_points(vertices, np.array([[0, 1, 9]]), 5, np.random.default_rng(0))
