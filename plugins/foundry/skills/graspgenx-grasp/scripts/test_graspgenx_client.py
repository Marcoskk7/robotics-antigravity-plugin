"""Tests for the thin GraspGenX ZMQ client (no server, GPU or model needed)."""

from __future__ import annotations

import json
import os
import socket
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

import msgpack
import numpy as np
import zmq

sys.path.insert(0, str(Path(__file__).resolve().parent))

import graspgenx_client as gg


class _FakeServer:
    """In-process ZMQ REP server speaking the GraspGenX wire protocol."""

    def __init__(self) -> None:
        self._ctx = zmq.Context()
        self._sock = self._ctx.socket(zmq.REP)
        self._sock.setsockopt(zmq.LINGER, 0)
        self._sock.setsockopt(zmq.RCVTIMEO, 50)
        self.port = self._sock.bind_to_random_port("tcp://127.0.0.1")
        self.requests: list[dict] = []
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
            self._sock.send(msgpack.packb(self._reply(request), use_bin_type=True))

    @staticmethod
    def _reply(request: dict) -> dict:
        action = request.get("action")
        if action == "health":
            return {"status": "ok"}
        if action == "infer":
            if request.get("gripper_name") == "unknown":
                return {"error": "Unknown gripper 'unknown'"}
            return {
                "grasps": np.arange(32, dtype=np.float32).reshape(2, 4, 4),
                "confidences": np.array([0.9, 0.8], dtype=np.float32),
                "gripper_name": request.get("gripper_name"),
                "timing": {"infer_ms": 1.0},
            }
        return {"error": f"unknown action {action!r}"}

    def close(self) -> None:
        self._stop.set()
        self._thread.join(timeout=2.0)
        self._sock.close(linger=0)
        self._ctx.term()


class _IsolatedConfig(unittest.TestCase):
    """Clears the environment and points XDG_CONFIG_HOME at a temp dir."""

    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.xdg = Path(tmp.name)
        patcher = mock.patch.dict(os.environ, {"XDG_CONFIG_HOME": str(self.xdg)}, clear=True)
        patcher.start()
        self.addCleanup(patcher.stop)

    def _write_config(self, payload) -> Path:
        path = gg.config_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        text = payload if isinstance(payload, str) else json.dumps(payload)
        path.write_text(text, encoding="utf-8")
        return path


class ConfigTests(_IsolatedConfig):
    def test_unconfigured_status(self) -> None:
        self.assertIsNone(gg.load_connection())
        result = gg.status()
        self.assertFalse(result.configured)
        self.assertFalse(result.reachable)
        self.assertIn("GRASPGENX_HOST", result.message)
        self.assertIn(str(gg.config_path()), result.message)

    def test_config_file_is_read(self) -> None:
        self._write_config({"host": "127.0.0.1", "port": 5566})
        self.assertEqual(gg.load_connection(), gg.Connection("127.0.0.1", 5566))

    def test_env_overrides_config_file(self) -> None:
        self._write_config({"host": "10.0.0.1", "port": 1111})
        os.environ["GRASPGENX_HOST"] = "127.0.0.1"
        os.environ["GRASPGENX_PORT"] = "5566"
        self.assertEqual(gg.load_connection(), gg.Connection("127.0.0.1", 5566))

    def test_partial_env_is_invalid(self) -> None:
        os.environ["GRASPGENX_HOST"] = "127.0.0.1"
        with self.assertRaises(gg.GraspGenXError):
            gg.load_connection()
        result = gg.status()
        self.assertFalse(result.configured)
        self.assertFalse(result.reachable)
        self.assertIn("GRASPGENX_PORT", result.message)

    def test_invalid_config_file_is_reported(self) -> None:
        path = self._write_config("{not json")
        result = gg.status()
        self.assertFalse(result.configured)
        self.assertIn(str(path), result.message)
        self._write_config({"host": "127.0.0.1", "port": 70000})
        with self.assertRaises(gg.GraspGenXError):
            gg.load_connection()

    def test_infer_without_config_raises(self) -> None:
        with self.assertRaises(gg.GraspGenXError):
            gg.infer(np.zeros((8, 3), dtype=np.float32), "airbot_g2")


class ServerRoundTripTests(_IsolatedConfig):
    def setUp(self) -> None:
        super().setUp()
        self.server = _FakeServer()
        self.addCleanup(self.server.close)
        os.environ["GRASPGENX_HOST"] = "127.0.0.1"
        os.environ["GRASPGENX_PORT"] = str(self.server.port)

    def test_status_reachable(self) -> None:
        result = gg.status(timeout_ms=1000)
        self.assertTrue(result.configured)
        self.assertTrue(result.reachable)
        self.assertEqual(result.port, self.server.port)
        self.assertEqual(self.server.requests[-1], {"action": "health"})

    def test_infer_roundtrip_defaults_to_all_generated(self) -> None:
        point_cloud = np.zeros((16, 3), dtype=np.float32)
        grasps, confidences = gg.infer(point_cloud, "airbot_g2", num_grasps=300, timeout_ms=2000)
        request = self.server.requests[-1]
        self.assertEqual(request["action"], "infer")
        self.assertEqual(request["gripper_name"], "airbot_g2")
        self.assertEqual(request["num_grasps"], 300)
        self.assertEqual(request["topk_num_grasps"], 300)
        self.assertEqual(request["grasp_threshold"], -1.0)
        self.assertEqual(request["point_cloud"].shape, (16, 3))
        self.assertEqual(request["point_cloud"].dtype, np.float32)
        self.assertEqual(grasps.shape, (2, 4, 4))
        self.assertEqual(grasps.dtype, np.float32)
        self.assertEqual(confidences.shape, (2,))
        self.assertAlmostEqual(float(confidences[0]), 0.9, places=6)

    def test_infer_topk_override(self) -> None:
        gg.infer(np.zeros((4, 3), dtype=np.float32), "airbot_g2", num_grasps=300,
                 topk_num_grasps=50, timeout_ms=2000)
        self.assertEqual(self.server.requests[-1]["topk_num_grasps"], 50)

    def test_infer_server_error_raises(self) -> None:
        with self.assertRaisesRegex(gg.GraspGenXError, "Unknown gripper"):
            gg.infer(np.zeros((4, 3), dtype=np.float32), "unknown", timeout_ms=2000)

    def test_status_unreachable_after_timeout(self) -> None:
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            closed_port = sock.getsockname()[1]
        os.environ["GRASPGENX_PORT"] = str(closed_port)
        result = gg.status(timeout_ms=100)
        self.assertTrue(result.configured)
        self.assertFalse(result.reachable)
        self.assertIn("unreachable", result.message)


if __name__ == "__main__":
    unittest.main()
