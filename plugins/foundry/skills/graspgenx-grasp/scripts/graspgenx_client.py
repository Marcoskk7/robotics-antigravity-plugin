"""Thin ZMQ client for a deployed GraspGenX grasp-generation server.

Only needs pyzmq, msgpack, msgpack-numpy and numpy; the model stays on the
GPU server. Configuration is explicit (no implicit host/port):

1. environment: ``GRASPGENX_HOST`` and ``GRASPGENX_PORT`` (same names as
   NVIDIA's MCP bridge), then
2. ``$XDG_CONFIG_HOME/graspgenx/config.json`` (default
   ``~/.config/graspgenx/config.json``) with ``{"host": ..., "port": ...}``.

Call :func:`status` first; when it is not reachable, callers should fall back
to their task's existing grasp strategy.
"""

from __future__ import annotations

import json
import os
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import msgpack
import msgpack_numpy
import numpy as np
import zmq

msgpack_numpy.patch()

DEFAULT_STATUS_TIMEOUT_MS = 1500
DEFAULT_INFER_TIMEOUT_MS = 60_000


class GraspGenXError(RuntimeError):
    """GraspGenX client error (configuration, transport, or server-side)."""


@dataclass(frozen=True)
class Connection:
    host: str
    port: int


@dataclass(frozen=True)
class Status:
    configured: bool
    reachable: bool
    host: str | None
    port: int | None
    message: str


def config_path() -> Path:
    xdg = os.environ.get("XDG_CONFIG_HOME")
    base = Path(xdg) if xdg else Path.home() / ".config"
    return base / "graspgenx" / "config.json"


def _unconfigured_message() -> str:
    return (
        "GraspGenX is not configured. Set GRASPGENX_HOST and GRASPGENX_PORT, "
        f'or create {config_path()} with {{"host": "127.0.0.1", "port": 5566}}.'
    )


def _parse_port(raw: object, source: str) -> int:
    if isinstance(raw, (bool, float)):
        raise GraspGenXError(f"{source} must be an integer in 1..65535; got {raw!r}")
    try:
        port = int(raw)  # type: ignore[arg-type]
    except (TypeError, ValueError) as exc:
        raise GraspGenXError(f"{source} must be an integer in 1..65535; got {raw!r}") from exc
    if not 1 <= port <= 65535:
        raise GraspGenXError(f"{source} must be an integer in 1..65535; got {port}")
    return port


def load_connection() -> Connection | None:
    """Return the configured connection, or None when nothing is configured.

    Raises GraspGenXError when configuration is present but invalid.
    """
    env_host = os.environ.get("GRASPGENX_HOST")
    env_port = os.environ.get("GRASPGENX_PORT")
    if env_host is not None or env_port is not None:
        if not env_host or not env_host.strip() or env_port is None or not str(env_port).strip():
            raise GraspGenXError(
                "Set both GRASPGENX_HOST and GRASPGENX_PORT to configure GraspGenX "
                f"(or unset both and create {config_path()})."
            )
        return Connection(env_host.strip(), _parse_port(env_port, "GRASPGENX_PORT"))

    path = config_path()
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise GraspGenXError(f"Cannot read GraspGenX config {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise GraspGenXError(f"GraspGenX config {path} must be a JSON object with 'host' and 'port'.")
    host = data.get("host")
    if not isinstance(host, str) or not host.strip():
        raise GraspGenXError(f"GraspGenX config {path} needs a non-empty string 'host'.")
    return Connection(host.strip(), _parse_port(data.get("port"), f"GraspGenX config {path} 'port'"))


def _request(conn: Connection, payload: dict, timeout_ms: int) -> dict:
    socket = zmq.Context.instance().socket(zmq.REQ)
    socket.setsockopt(zmq.LINGER, 0)
    socket.setsockopt(zmq.RCVTIMEO, int(timeout_ms))
    socket.setsockopt(zmq.SNDTIMEO, int(timeout_ms))
    try:
        socket.connect(f"tcp://{conn.host}:{conn.port}")
        socket.send(msgpack.packb(payload, use_bin_type=True))
        raw = socket.recv()
    except zmq.Again as exc:
        raise GraspGenXError(
            f"No reply from GraspGenX server at {conn.host}:{conn.port} within {timeout_ms} ms"
        ) from exc
    except zmq.ZMQError as exc:
        raise GraspGenXError(f"ZMQ error talking to {conn.host}:{conn.port}: {exc}") from exc
    finally:
        socket.close(linger=0)

    reply = msgpack.unpackb(raw, raw=False)
    if not isinstance(reply, dict):
        raise GraspGenXError(f"Unexpected GraspGenX reply type: {type(reply).__name__}")
    if "error" in reply:
        raise GraspGenXError(f"GraspGenX server error: {reply['error']}")
    return reply


def status(timeout_ms: int = DEFAULT_STATUS_TIMEOUT_MS) -> Status:
    """Check configuration and reachability (short timeout, never raises)."""
    try:
        conn = load_connection()
    except GraspGenXError as exc:
        return Status(False, False, None, None, str(exc))
    if conn is None:
        return Status(False, False, None, None, _unconfigured_message())
    try:
        reply = _request(conn, {"action": "health"}, timeout_ms)
    except GraspGenXError as exc:
        return Status(True, False, conn.host, conn.port, f"GraspGenX at {conn.host}:{conn.port} is unreachable: {exc}")
    if reply.get("status") != "ok":
        return Status(True, False, conn.host, conn.port, f"Unexpected GraspGenX health reply: {reply!r}")
    return Status(True, True, conn.host, conn.port, f"GraspGenX server reachable at {conn.host}:{conn.port}")


def infer(
    point_cloud: np.ndarray,
    gripper_name: str,
    *,
    num_grasps: int = 1000,
    grasp_threshold: float = -1.0,
    topk_num_grasps: int | None = None,
    timeout_ms: int = DEFAULT_INFER_TIMEOUT_MS,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate grasps for a point cloud in metres; return (grasps, confidences).

    grasps: (K, 4, 4) float32 gripper-base poses in the point cloud's frame
    (+Z approach along the fingers, +X closing direction).
    confidences: (K,) float32, higher is better.

    ``topk_num_grasps=None`` defaults to ``num_grasps`` (all generated grasps
    up to that count). The server only defaults to 100 when -1 is sent with
    ``grasp_threshold=-1``, so do not pass -1 to mean "all".

    Raises GraspGenXError when unconfigured, unreachable or the server errors.
    """
    pc = np.asarray(point_cloud, dtype=np.float32)
    if pc.ndim != 2 or pc.shape[1] != 3 or len(pc) == 0:
        raise ValueError(f"point_cloud must be non-empty (N, 3) in metres; got {pc.shape}")
    if not isinstance(gripper_name, str) or not gripper_name:
        raise ValueError("gripper_name must be a non-empty string")
    conn = load_connection()
    if conn is None:
        raise GraspGenXError(_unconfigured_message())
    payload = {
        "action": "infer",
        "point_cloud": pc,
        "gripper_name": gripper_name,
        "num_grasps": int(num_grasps),
        "grasp_threshold": float(grasp_threshold),
        "topk_num_grasps": int(num_grasps if topk_num_grasps is None else topk_num_grasps),
    }
    reply = _request(conn, payload, timeout_ms)
    grasps = np.asarray(reply["grasps"], dtype=np.float32)
    confidences = np.asarray(reply["confidences"], dtype=np.float32)
    if grasps.ndim != 3 or grasps.shape[1:] != (4, 4) or confidences.shape != (grasps.shape[0],):
        raise GraspGenXError(
            f"Unexpected GraspGenX reply shapes: grasps {grasps.shape}, confidences {confidences.shape}"
        )
    return grasps, confidences


def _main(argv: list[str]) -> int:
    if argv == ["status"]:
        result = status()
        print(json.dumps(asdict(result), ensure_ascii=False, indent=2))
        return 0 if result.reachable else 1
    print("usage: graspgenx_client.py status", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(_main(sys.argv[1:]))
