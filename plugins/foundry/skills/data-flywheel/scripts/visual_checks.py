"""Reusable visual validity checks for data-flywheel episodes.

Task-agnostic visibility admission using MuJoCo native segmentation and
lightweight ray-casting during replay:

* Per-frame target visibility is measured by the modal/amodal visible fraction
  (``visib_fract = visible_pixels / amodal_pixels``). A fast CPU frustum +
  ``mj_ray`` precheck skips the target-only amodal render on clearly unoccluded
  or out-of-FOV frames.
* ``mj_ray`` hits classify the primary occluder into ``eef`` (gripper/fingers),
  ``arm_body`` (arm links/housing), or ``env`` so expected grasp occlusion can
  be exempted by phase or physical contact without pixel-level attribution.
* ``arm_frame_occupancy`` is read from the same modal segmentation frame (no
  extra depth render) to expose severe camera lens intrusion.
* Segmentation images are never persisted to disk or written into training
  datasets; only scalar episode metrics and a lightweight
  :class:`VisualCheckResult` (subclass of :class:`physical_checks.CheckResult`)
  are returned.

By default (v1 policy), only ``required_visible`` targets that are completely
invisible across the whole episode fail admission; stricter ratio, duration,
and intrusion bounds are optional parameters so real datasets can calibrate
them first.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import mujoco
import numpy as np

from dataset import list_demos, read_meta
from physical_checks import CheckResult
from replay import ReplayError, replay_file
from task import Task

DEFAULT_MIN_PIXELS = 1
DEFAULT_MIN_VISIB_FRACT = 0.10
DEFAULT_IMAGE_SIZE = (224, 224)
_EPS = 1e-9
_RAY_REL_MARGIN = 1e-3
_RAY_SELF_TOL = 1e-4
# Match MuJoCo's default MjvOption.geomgroup (groups 0, 1, 2 are rendered; 3..5 are hidden).
_VISIBLE_GEOMGROUP = np.array([1, 1, 1, 0, 0, 0], dtype=np.uint8)


@dataclass(frozen=True)
class VisualTarget:
    """Target object whose visibility is tracked during replay."""

    name: str
    bodies: tuple[str, ...] = ()
    geoms: tuple[str, ...] = ()
    prefixes: tuple[str, ...] = ()
    required_visible: bool = True


@dataclass(frozen=True)
class VisualCheckConfig:
    """Configuration for replay-time visual validity checking."""

    targets: tuple[VisualTarget, ...]
    cameras: tuple[str, ...] = ()
    image_size: tuple[int, int] = DEFAULT_IMAGE_SIZE
    eef_bodies: tuple[str, ...] = ()
    eef_geoms: tuple[str, ...] = ()
    eef_prefixes: tuple[str, ...] = ()
    arm_bodies: tuple[str, ...] = ()
    arm_geoms: tuple[str, ...] = ()
    arm_prefixes: tuple[str, ...] = ()
    min_pixels: int = DEFAULT_MIN_PIXELS
    min_visib_fract: float = DEFAULT_MIN_VISIB_FRACT
    eef_exempt_phases: tuple[str, ...] = ()
    exempt_eef_on_contact: bool = True
    ray_precheck: bool = True  # Fast approximate skip of amodal render; set False for exact partial-occlusion ratios.
    # Optional v2 gating thresholds (None = record only, do not reject in v1).
    min_visible_frame_ratio: float | None = None
    max_invisible_duration_s: float | None = None
    max_abnormal_invisible_duration_s: float | None = None
    max_arm_frame_occupancy: float | None = None


@dataclass(frozen=True)
class VisualCheckResult(CheckResult):
    """Visual admission result with lightweight Agent-readable diagnostics."""

    diagnostics: Mapping[str, Any] = field(default_factory=dict)


def _subtree_body_ids(model: Any, root_names: Sequence[str]) -> set[int]:
    if not root_names:
        return set()
    roots: set[int] = set()
    for name in root_names:
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
        if bid < 0:
            raise ValueError(f"body {name!r} not found in the model")
        roots.add(int(bid))
    selected = set(roots)
    # Parent body IDs are topologically ordered in MuJoCo (parent < child).
    for bid in range(model.nbody):
        if int(model.body_parentid[bid]) in selected:
            selected.add(bid)
    return selected


def resolve_geom_ids(
    model: Any,
    *,
    bodies: Sequence[str] = (),
    geoms: Sequence[str] = (),
    prefixes: Sequence[str] = (),
    require_nonempty: bool = False,
    label: str = "geom group",
) -> frozenset[int]:
    """Resolve explicit body subtrees, geom names, and name prefixes to geom IDs."""
    ids: set[int] = set()
    body_ids = _subtree_body_ids(model, bodies)
    if body_ids:
        for gid in range(model.ngeom):
            if int(model.geom_bodyid[gid]) in body_ids:
                ids.add(gid)
    for name in geoms:
        gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
        if gid < 0:
            raise ValueError(f"geom {name!r} not found in the model")
        ids.add(int(gid))
    if prefixes:
        for gid in range(model.ngeom):
            gname = model.geom(gid).name
            if gname and any(gname.startswith(prefix) for prefix in prefixes):
                ids.add(gid)
    if require_nonempty and not ids:
        raise ValueError(f"{label} resolved to zero geoms in the model")
    return frozenset(ids)


def _geom_lut(ngeom: int, geom_ids: frozenset[int]) -> np.ndarray:
    lut = np.zeros(ngeom, dtype=bool)
    if geom_ids:
        lut[list(geom_ids)] = True
    return lut


def _validate_thresholds(
    *,
    min_pixels: int,
    min_visib_fract: float,
    min_visible_frame_ratio: float | None = None,
    max_invisible_duration_s: float | None = None,
    max_abnormal_invisible_duration_s: float | None = None,
    max_arm_frame_occupancy: float | None = None,
) -> None:
    if isinstance(min_pixels, bool) or not isinstance(min_pixels, int) or min_pixels < 1:
        raise ValueError("min_pixels must be an integer >= 1")
    if not np.isfinite(min_visib_fract) or not (0.0 <= float(min_visib_fract) <= 1.0):
        raise ValueError("min_visib_fract must be in [0.0, 1.0]")
    for name, value, upper in (
        ("min_visible_frame_ratio", min_visible_frame_ratio, 1.0),
        ("max_invisible_duration_s", max_invisible_duration_s, None),
        ("max_abnormal_invisible_duration_s", max_abnormal_invisible_duration_s, None),
        ("max_arm_frame_occupancy", max_arm_frame_occupancy, 1.0),
    ):
        if value is None:
            continue
        if isinstance(value, bool) or not np.isfinite(value) or float(value) < 0.0:
            raise ValueError(f"{name} must be a finite number >= 0")
        if upper is not None and float(value) > upper:
            raise ValueError(f"{name} must be <= {upper}")


def _target_sample_points(
    model: Any, data: Any, geom_ids: tuple[int, ...]
) -> tuple[np.ndarray, float]:
    """Return representative 3D sample points and bounding radius around centroid."""
    centers = data.geom_xpos[list(geom_ids)]  # (G, 3)
    radii = model.geom_rbound[list(geom_ids)]  # (G,)
    centroid = centers.mean(axis=0)
    max_r = float(np.max(np.linalg.norm(centers - centroid, axis=1) + radii))
    pts = [centroid]
    for gid in geom_ids:
        c = data.geom_xpos[gid]
        r = float(model.geom_rbound[gid])
        pts.append(c)
        if r > 1e-4:
            # Keep 6 axis probes strictly inside the geom's own extent so
            # resting objects do not poke probes into a supporting table.
            off = 0.35 * r
            gtype = int(model.geom_type[gid])
            if gtype == int(mujoco.mjtGeom.mjGEOM_BOX):
                off = 0.45 * float(np.min(model.geom_size[gid]))
            elif gtype in (int(mujoco.mjtGeom.mjGEOM_CYLINDER), int(mujoco.mjtGeom.mjGEOM_CAPSULE)):
                off = 0.45 * float(min(model.geom_size[gid, 0], model.geom_size[gid, 1]))
            elif gtype == int(mujoco.mjtGeom.mjGEOM_SPHERE):
                off = 0.45 * float(model.geom_size[gid, 0])
            for axis in range(3):
                for sign in (-1.0, 1.0):
                    p = c.copy()
                    p[axis] += sign * off
                    pts.append(p)
    # Cap sample points per target so ray probing stays microsecond-fast.
    arr = np.asarray(pts, dtype=np.float64)
    if len(arr) > 15:
        idx = np.linspace(0, len(arr) - 1, 15, dtype=int)
        arr = arr[idx]
    return arr, max_r


def _frustum_status(
    cam_pos: np.ndarray,
    cam_rot: np.ndarray,
    fovy_deg: float,
    height: int,
    width: int,
    center_world: np.ndarray,
    radius: float,
    *,
    znear: float = 1e-3,
    orthographic: bool = False,
) -> tuple[bool, bool]:
    """Return ``(completely_outside, completely_inside)`` for a target bounding sphere.

    MuJoCo camera convention: ``-z`` forward, ``+x`` right, ``+y`` up.
    """
    if orthographic:
        return False, False
    rel = cam_rot.T @ (center_world - cam_pos)
    depth = float(-rel[2])
    if depth + radius <= znear:
        return True, False
    tan_y = float(np.tan(np.deg2rad(fovy_deg) * 0.5))
    tan_x = tan_y * (width / float(height))
    if depth <= znear:
        return False, False
    lim_x = depth * tan_x
    lim_y = depth * tan_y
    margin_x = radius * math.hypot(1.0, tan_x)
    margin_y = radius * math.hypot(1.0, tan_y)
    abs_x, abs_y = abs(float(rel[0])), abs(float(rel[1]))
    completely_outside = (abs_x - margin_x > lim_x) or (abs_y - margin_y > lim_y)
    completely_inside = (depth - radius > znear) and (abs_x + margin_x < lim_x) and (abs_y + margin_y < lim_y)
    return completely_outside, completely_inside


def _ray_probe(
    model: Any,
    data: Any,
    cam_pos: np.ndarray,
    cam_rot: np.ndarray,
    fovy_deg: float,
    height: int,
    width: int,
    target_geom_ids: tuple[int, ...],
    target_set: frozenset[int],
    eef_set: frozenset[int],
    arm_set: frozenset[int],
    *,
    znear: float = 1e-3,
    orthographic: bool = False,
) -> tuple[bool, bool, str]:
    """Cast lightweight ``mj_ray`` probes from camera to target.

    Returns ``(all_clear_in_fov, outside_fov, primary_occluder)`` where
    ``primary_occluder`` is one of ``"none"``, ``"out_of_fov"``, ``"eef"``,
    ``"arm_body"``, or ``"env"``.
    """
    points, radius = _target_sample_points(model, data, target_geom_ids)
    outside, inside = _frustum_status(
        cam_pos,
        cam_rot,
        fovy_deg,
        height,
        width,
        points[0],
        radius,
        znear=znear,
        orthographic=orthographic,
    )
    if outside:
        return False, True, "out_of_fov"

    geom_out = np.zeros(1, dtype=np.int32)
    blocker_counts = {"eef": 0, "arm_body": 0, "env": 0}
    total_rays = 0
    ortho_dir = -cam_rot[:, 2]
    for pt in points:
        if orthographic:
            dist = float((pt - cam_pos) @ ortho_dir)
            if dist <= 1e-5:
                continue
            origin = pt - ortho_dir * dist
            direction = ortho_dir
        else:
            vec = pt - cam_pos
            dist = float(np.linalg.norm(vec))
            if dist <= 1e-5:
                continue
            origin = cam_pos
            direction = vec / dist
        total_rays += 1
        # Test the same geom groups that MuJoCo's default MjvOption renders (0, 1, 2).
        hit_dist = float(
            mujoco.mj_ray(model, data, origin, direction, _VISIBLE_GEOMGROUP, 1, -1, geom_out)
        )
        hit_gid = int(geom_out[0])
        if hit_gid in target_set or hit_dist < 0.0 or hit_dist >= dist * (1.0 - _RAY_REL_MARGIN) - _RAY_SELF_TOL:
            continue
        elif hit_gid in eef_set:
            blocker_counts["eef"] += 1
        elif hit_gid in arm_set:
            blocker_counts["arm_body"] += 1
        else:
            blocker_counts["env"] += 1

    blocked = sum(blocker_counts.values())
    if blocked == 0:
        return inside and total_rays > 0, False, "none"
    primary = max(blocker_counts, key=blocker_counts.__getitem__)
    return False, False, primary


def _render_amodal_pixels(
    renderer: Any,
    model: Any,
    data: Any,
    camera: str,
    cam_pos: np.ndarray,
    cam_rot: np.ndarray,
    target_set: frozenset[int],
    target_lut: np.ndarray,
    *,
    scene_fresh: bool,
) -> int:
    """Render target-only amodal segmentation without mutating ``model`` or ``data``."""
    if not scene_fresh:
        renderer.update_scene(data, camera=camera)
    # Place hidden geoms far behind the camera (+z in MuJoCo camera frame) with
    # zeroed transform/size so primitives, meshes, and planes are all culled.
    behind_cam = cam_pos + 1e6 * cam_rot[:, 2]
    geom_type = int(mujoco.mjtObj.mjOBJ_GEOM)
    scene = renderer.scene
    for i in range(scene.ngeom):
        g = scene.geoms[i]
        if not (int(g.objtype) == geom_type and int(g.objid) in target_set):
            g.pos[:] = behind_cam
            g.mat[:] = 0.0
            g.size[:] = 0.0
    seg = renderer.render()
    is_geom = seg[..., 1] == geom_type
    ids = seg[..., 0]
    valid = is_geom & (ids >= 0) & (ids < model.ngeom)
    return int(target_lut[ids[valid]].sum())


def _target_in_eef_contact(
    data: Any, target_set: frozenset[int], eef_set: frozenset[int]
) -> bool:
    if not eef_set or data.ncon == 0:
        return False
    for idx in range(int(data.ncon)):
        c = data.contact[idx]
        if float(c.dist) > 1e-4:
            continue
        g1, g2 = int(c.geom1), int(c.geom2)
        if (g1 in target_set and g2 in eef_set) or (g2 in target_set and g1 in eef_set):
            return True
    return False


class VisualValidityTracker:
    """Replay ``render(model, data, step)`` callback tracking visual validity.

    Only scalar per-frame statistics are retained in memory; segmentation
    buffers are discarded immediately after counting pixels.
    """

    def __init__(
        self,
        model: Any,
        config: VisualCheckConfig,
        *,
        cameras: Sequence[str] | None = None,
        renderer: Any | None = None,
    ):
        _validate_thresholds(
            min_pixels=config.min_pixels,
            min_visib_fract=config.min_visib_fract,
            min_visible_frame_ratio=config.min_visible_frame_ratio,
            max_invisible_duration_s=config.max_invisible_duration_s,
            max_abnormal_invisible_duration_s=config.max_abnormal_invisible_duration_s,
            max_arm_frame_occupancy=config.max_arm_frame_occupancy,
        )
        cam_names = tuple(cameras if cameras is not None else config.cameras)
        if not cam_names:
            raise ValueError("at least one camera is required for visual validity checking")
        if not config.targets:
            raise ValueError("at least one VisualTarget is required")
        seen_names: set[str] = set()
        for target in config.targets:
            if not target.name or target.name in seen_names:
                raise ValueError(f"duplicate or empty VisualTarget name: {target.name!r}")
            seen_names.add(target.name)

        self.cam_ids: dict[str, int] = {}
        self.cam_fovy: dict[str, float] = {}
        self.cam_ortho: dict[str, bool] = {}
        for name in cam_names:
            cid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, name)
            if cid < 0:
                raise ValueError(f"camera {name!r} not found in the model")
            self.cam_ids[name] = int(cid)
            self.cam_ortho[name] = (
                int(model.cam_projection[cid]) == int(mujoco.mjtProjection.mjPROJ_ORTHOGRAPHIC)
            )
            sensor_y = float(model.cam_sensorsize[cid, 1])
            focal_y = float(model.cam_intrinsic[cid, 1])
            if sensor_y > 0.0 and focal_y > 0.0:
                fovy = float(np.rad2deg(2.0 * np.arctan(sensor_y / (2.0 * focal_y))))
            else:
                fovy = float(model.cam_fovy[cid])
            self.cam_fovy[name] = fovy

        self.model = model
        self.config = config
        self.cameras = cam_names
        self.height, self.width = int(config.image_size[0]), int(config.image_size[1])
        if self.height <= 0 or self.width <= 0:
            raise ValueError(f"image_size must be positive, got {config.image_size!r}")
        self.total_pixels = self.height * self.width
        self.znear = max(1e-4, float(model.vis.map.znear * model.stat.extent))

        # Resolve semantic geom sets with clean precedence: target > eef > arm_body.
        self.target_geoms: dict[str, frozenset[int]] = {}
        self.target_geom_tuples: dict[str, tuple[int, ...]] = {}
        self.target_luts: dict[str, np.ndarray] = {}
        all_target_geoms: set[int] = set()
        for target in config.targets:
            gids = resolve_geom_ids(
                model,
                bodies=target.bodies,
                geoms=target.geoms,
                prefixes=target.prefixes,
                require_nonempty=True,
                label=f"target {target.name!r}",
            )
            self.target_geoms[target.name] = gids
            vis_gids = tuple(sorted(g for g in gids if int(model.geom_group[g]) < 3))
            self.target_geom_tuples[target.name] = vis_gids or tuple(sorted(gids))
            self.target_luts[target.name] = _geom_lut(model.ngeom, gids)
            all_target_geoms.update(gids)

        raw_eef = resolve_geom_ids(
            model,
            bodies=config.eef_bodies,
            geoms=config.eef_geoms,
            prefixes=config.eef_prefixes,
            require_nonempty=False,
            label="eef",
        )
        raw_arm = resolve_geom_ids(
            model,
            bodies=config.arm_bodies,
            geoms=config.arm_geoms,
            prefixes=config.arm_prefixes,
            require_nonempty=False,
            label="arm_body",
        )
        self.eef_geoms = frozenset(raw_eef - all_target_geoms)
        self.arm_geoms = frozenset(raw_arm - all_target_geoms - self.eef_geoms)
        self.arm_lut = _geom_lut(model.ngeom, self.arm_geoms)

        self._owns_renderer = renderer is None
        self.renderer = mujoco.Renderer(model, self.height, self.width) if renderer is None else renderer

        self._records: list[dict[str, Any]] = []

    def __call__(self, model: Any, data: Any, step: int) -> None:
        geom_type = int(mujoco.mjtObj.mjOBJ_GEOM)
        contacts = {
            target.name: _target_in_eef_contact(data, self.target_geoms[target.name], self.eef_geoms)
            for target in self.config.targets
        }
        per_camera: dict[str, dict[str, Any]] = {}
        self.renderer.enable_segmentation_rendering()
        try:
            for cam in self.cameras:
                cid = self.cam_ids[cam]
                cam_pos = data.cam_xpos[cid].copy()
                cam_rot = data.cam_xmat[cid].reshape(3, 3).copy()
                self.renderer.update_scene(data, camera=cam)
                seg = self.renderer.render()
                if seg.shape[:2] != (self.height, self.width):
                    raise ValueError(
                        f"renderer output size {seg.shape[:2]} != config.image_size {(self.height, self.width)}"
                    )
                ids = seg[..., 0]
                valid = (seg[..., 1] == geom_type) & (ids >= 0) & (ids < model.ngeom)
                valid_ids = ids[valid]
                arm_occ = (
                    float(self.arm_lut[valid_ids].sum()) / float(self.total_pixels)
                    if self.arm_geoms
                    else 0.0
                )
                target_obs: dict[str, dict[str, Any]] = {}
                scene_fresh = True
                for target in self.config.targets:
                    tname = target.name
                    tset = self.target_geoms[tname]
                    tlut = self.target_luts[tname]
                    px_visib = int(tlut[valid_ids].sum())

                    all_clear, outside_fov, occluder = _ray_probe(
                        model,
                        data,
                        cam_pos,
                        cam_rot,
                        self.cam_fovy[cam],
                        self.height,
                        self.width,
                        self.target_geom_tuples[tname],
                        tset,
                        self.eef_geoms,
                        self.arm_geoms,
                        znear=self.znear,
                        orthographic=self.cam_ortho[cam],
                    )

                    used_amodal = False
                    if outside_fov and px_visib == 0:
                        px_amodal = 0
                        visib_fract = 0.0
                        occluder = "out_of_fov"
                    elif (
                        self.config.ray_precheck
                        and all_clear
                        and px_visib >= self.config.min_pixels
                    ):
                        px_amodal = px_visib
                        visib_fract = 1.0
                        occluder = "none"
                    else:
                        used_amodal = True
                        px_amodal = _render_amodal_pixels(
                            self.renderer,
                            model,
                            data,
                            cam,
                            cam_pos,
                            cam_rot,
                            tset,
                            tlut,
                            scene_fresh=scene_fresh,
                        )
                        scene_fresh = False
                        if px_amodal <= 0:
                            visib_fract = 0.0
                            occluder = "out_of_fov"
                        else:
                            visib_fract = min(1.0, float(px_visib) / float(px_amodal))
                            if visib_fract >= 1.0 - _EPS:
                                occluder = "none"

                    target_obs[tname] = {
                        "px_visib": px_visib,
                        "px_amodal": px_amodal,
                        "visib_fract": visib_fract,
                        "occluder": occluder,
                        "used_amodal": used_amodal,
                    }
                per_camera[cam] = {"arm_frame_occupancy": arm_occ, "targets": target_obs}
        finally:
            self.renderer.disable_segmentation_rendering()

        self._records.append(
            {
                "step": int(step),
                "time_s": float(data.time),
                "eef_contact": contacts,
                "cameras": per_camera,
            }
        )

    def take(self) -> list[dict[str, Any]]:
        """Return recorded per-step metrics and reset buffers for the next episode."""
        records = self._records
        self._records = []
        return records

    def close(self) -> None:
        if self._owns_renderer:
            self.renderer.close()


def _max_consecutive_duration(flags: Sequence[bool], dt_s: float) -> tuple[int, float, int]:
    """Return ``(max_run_frames, max_run_s, worst_start_index)`` for True runs."""
    best_len, best_start = 0, -1
    cur_len, cur_start = 0, -1
    for i, flag in enumerate(flags):
        if flag:
            if cur_len == 0:
                cur_start = i
            cur_len += 1
            if cur_len > best_len:
                best_len, best_start = cur_len, cur_start
        else:
            cur_len = 0
    return best_len, float(best_len) * dt_s, best_start


def _is_frame_visible(obs: Mapping[str, Any], min_pixels: int, min_visib_fract: float) -> bool:
    return int(obs["px_visib"]) >= min_pixels and float(obs["visib_fract"]) >= min_visib_fract - _EPS


def _is_eef_exempt(
    occluder: str,
    *,
    phase: str | None,
    in_eef_contact: bool,
    exempt_phases: frozenset[str],
    exempt_on_contact: bool,
) -> bool:
    if occluder != "eef":
        return False
    if exempt_phases and phase is not None and phase in exempt_phases:
        return True
    if exempt_on_contact and in_eef_contact:
        return True
    # If neither phases nor contact exemption is configured, do not silently exempt.
    return False


def _summarise_stream(
    frames: Sequence[Mapping[str, Any]],
    *,
    dt_s: float,
    min_pixels: int,
    min_visib_fract: float,
    phases: Sequence[str | None],
    eef_contacts: Sequence[bool],
    exempt_phases: frozenset[str],
    exempt_on_contact: bool,
) -> dict[str, Any]:
    n = len(frames)
    visible_flags: list[bool] = []
    invisible_flags: list[bool] = []
    abnormal_invisible_flags: list[bool] = []
    visib_fracts: list[float] = []
    occluder_counts: dict[str, int] = {}
    abnormal_occluder_counts: dict[str, int] = {}
    amodal_calls = 0

    for i, obs in enumerate(frames):
        vis = _is_frame_visible(obs, min_pixels, min_visib_fract)
        occ = str(obs["occluder"])
        visible_flags.append(vis)
        invisible_flags.append(not vis)
        if not vis:
            exempt = _is_eef_exempt(
                occ,
                phase=phases[i],
                in_eef_contact=eef_contacts[i],
                exempt_phases=exempt_phases,
                exempt_on_contact=exempt_on_contact,
            )
            abnormal_invisible_flags.append(not exempt)
            occluder_counts[occ] = occluder_counts.get(occ, 0) + 1
            if not exempt:
                abnormal_occluder_counts[occ] = abnormal_occluder_counts.get(occ, 0) + 1
        else:
            abnormal_invisible_flags.append(False)
        visib_fracts.append(float(obs["visib_fract"]))
        if obs.get("used_amodal"):
            amodal_calls += 1

    vis_count = sum(visible_flags)
    max_inv_frames, max_inv_s, inv_start = _max_consecutive_duration(invisible_flags, dt_s)
    max_abn_frames, max_abn_s, abn_start = _max_consecutive_duration(abnormal_invisible_flags, dt_s)
    primary_counts = abnormal_occluder_counts or occluder_counts
    primary_occluder = (
        max(primary_counts, key=primary_counts.__getitem__) if primary_counts else "none"
    )
    worst_idx = abn_start if abn_start >= 0 else (inv_start if inv_start >= 0 else int(np.argmin(visib_fracts)))
    return {
        "frames": n,
        "visible_frames": vis_count,
        "visible_frame_ratio": float(vis_count) / float(n),
        "mean_visib_fract": float(np.mean(visib_fracts)),
        "min_visib_fract": float(np.min(visib_fracts)),
        "max_invisible_frames": max_inv_frames,
        "max_invisible_duration_s": max_inv_s,
        "max_abnormal_invisible_frames": max_abn_frames,
        "max_abnormal_invisible_duration_s": max_abn_s,
        "primary_occluder": primary_occluder,
        "worst_frame_index": int(worst_idx),
        "amodal_render_fraction": float(amodal_calls) / float(n),
    }


def evaluate_episode_visibility(
    records: Sequence[Mapping[str, Any]],
    config: VisualCheckConfig,
    *,
    control_dt: float,
    phase_names: Sequence[str] | None = None,
) -> VisualCheckResult:
    """Evaluate per-episode visual validity from :class:`VisualValidityTracker` records.

    Pure function (never mutates ``records``). Returns :class:`VisualCheckResult`,
    which subclasses :class:`physical_checks.CheckResult` and includes concise
    Agent-actionable diagnostics.
    """
    if not records:
        raise ValueError("records must contain at least one frame")
    if not np.isfinite(control_dt) or control_dt <= 0:
        raise ValueError("control_dt must be a positive finite number")
    _validate_thresholds(
        min_pixels=config.min_pixels,
        min_visib_fract=config.min_visib_fract,
        min_visible_frame_ratio=config.min_visible_frame_ratio,
        max_invisible_duration_s=config.max_invisible_duration_s,
        max_abnormal_invisible_duration_s=config.max_abnormal_invisible_duration_s,
        max_arm_frame_occupancy=config.max_arm_frame_occupancy,
    )

    n = len(records)
    if phase_names is not None and len(phase_names) != n:
        raise ValueError(f"phase_names length {len(phase_names)} != records length {n}")
    phases: list[str | None] = (
        [p.decode("utf-8") if isinstance(p, (bytes, np.bytes_)) else str(p) for p in phase_names]
        if phase_names is not None
        else [None] * n
    )
    cameras = tuple(records[0]["cameras"].keys())
    exempt_phases = frozenset(config.eef_exempt_phases)

    per_camera_arm_occ = {
        cam: float(max(r["cameras"][cam]["arm_frame_occupancy"] for r in records))
        for cam in cameras
    }
    max_arm_occ = max(per_camera_arm_occ.values())

    conditions: dict[str, bool] = {}
    values: dict[str, float] = {
        "num_frames": float(n),
        "max_arm_frame_occupancy": max_arm_occ,
    }
    for cam, occ in per_camera_arm_occ.items():
        values[f"{cam}_max_arm_frame_occupancy"] = occ

    target_summaries: dict[str, Any] = {}
    failures: list[dict[str, Any]] = []
    reason_tags: list[str] = []
    total_amodal_fracs: list[float] = []

    for target in config.targets:
        tname = target.name
        eef_contacts = [bool(r["eef_contact"][tname]) for r in records]
        cam_stats: dict[str, dict[str, Any]] = {}
        for cam in cameras:
            cam_frames = [r["cameras"][cam]["targets"][tname] for r in records]
            stats = _summarise_stream(
                cam_frames,
                dt_s=control_dt,
                min_pixels=config.min_pixels,
                min_visib_fract=config.min_visib_fract,
                phases=phases,
                eef_contacts=eef_contacts,
                exempt_phases=exempt_phases,
                exempt_on_contact=config.exempt_eef_on_contact,
            )
            cam_stats[cam] = stats
            total_amodal_fracs.append(stats["amodal_render_fraction"])

        # Multi-view union: per frame pick the visible camera with highest
        # visible fraction; only on all-invisible frames prefer an exempted eef view.
        union_frames: list[dict[str, Any]] = []
        union_best_cam: list[str] = []
        for idx, r in enumerate(records):
            def _cam_key(c: str) -> tuple[bool, bool, float, int]:
                obs = r["cameras"][c]["targets"][tname]
                vis = _is_frame_visible(obs, config.min_pixels, config.min_visib_fract)
                exempt_tie = (not vis) and _is_eef_exempt(
                    str(obs["occluder"]),
                    phase=phases[idx],
                    in_eef_contact=eef_contacts[idx],
                    exempt_phases=exempt_phases,
                    exempt_on_contact=config.exempt_eef_on_contact,
                )
                return (vis, exempt_tie, float(obs["visib_fract"]), int(obs["px_visib"]))

            best_cam = max(cameras, key=_cam_key)
            union_best_cam.append(best_cam)
            union_frames.append(r["cameras"][best_cam]["targets"][tname])

        union_stats = _summarise_stream(
            union_frames,
            dt_s=control_dt,
            min_pixels=config.min_pixels,
            min_visib_fract=config.min_visib_fract,
            phases=phases,
            eef_contacts=eef_contacts,
            exempt_phases=exempt_phases,
            exempt_on_contact=config.exempt_eef_on_contact,
        )
        worst_idx = union_stats["worst_frame_index"]
        worst_step = int(records[worst_idx]["step"])
        worst_phase = phases[worst_idx]
        worst_cam = union_best_cam[worst_idx]

        prefix = f"{tname}_"
        values[f"{prefix}visible_frame_ratio"] = union_stats["visible_frame_ratio"]
        values[f"{prefix}mean_visib_fract"] = union_stats["mean_visib_fract"]
        values[f"{prefix}max_invisible_duration_s"] = union_stats["max_invisible_duration_s"]
        values[f"{prefix}max_abnormal_invisible_duration_s"] = union_stats["max_abnormal_invisible_duration_s"]
        for cam, stats in cam_stats.items():
            values[f"{prefix}{cam}_visible_frame_ratio"] = stats["visible_frame_ratio"]
            values[f"{prefix}{cam}_mean_visib_fract"] = stats["mean_visib_fract"]
            values[f"{prefix}{cam}_max_invisible_duration_s"] = stats["max_invisible_duration_s"]
            values[f"{prefix}{cam}_max_abnormal_invisible_duration_s"] = stats["max_abnormal_invisible_duration_s"]

        target_summaries[tname] = {
            "required_visible": target.required_visible,
            "union": {
                **union_stats,
                "worst_step": worst_step,
                "worst_phase": worst_phase,
                "worst_camera": worst_cam,
            },
            "cameras": cam_stats,
        }

        # Admission checks for this target.
        if target.required_visible:
            ever_visible = union_stats["visible_frames"] > 0
            conditions[f"{tname}_ever_visible"] = ever_visible
            if not ever_visible:
                occ = union_stats["primary_occluder"]
                reason_tags.append(f"{tname}:never_visible({occ})")
                failures.append(
                    {
                        "target": tname,
                        "condition": "ever_visible",
                        "primary_occluder": occ,
                        "worst_camera": worst_cam,
                        "worst_step": worst_step,
                        "worst_phase": worst_phase,
                        "visible_frame_ratio": 0.0,
                        "max_abnormal_invisible_duration_s": union_stats["max_abnormal_invisible_duration_s"],
                    }
                )
            if config.min_visible_frame_ratio is not None:
                ok = union_stats["visible_frame_ratio"] >= config.min_visible_frame_ratio - _EPS
                conditions[f"{tname}_visible_frame_ratio"] = ok
                if not ok:
                    occ = union_stats["primary_occluder"]
                    reason_tags.append(f"{tname}:low_visible_ratio({occ})")
                    failures.append(
                        {
                            "target": tname,
                            "condition": "visible_frame_ratio",
                            "primary_occluder": occ,
                            "worst_camera": worst_cam,
                            "worst_step": worst_step,
                            "worst_phase": worst_phase,
                            "visible_frame_ratio": union_stats["visible_frame_ratio"],
                            "limit": config.min_visible_frame_ratio,
                        }
                    )
            if config.max_invisible_duration_s is not None:
                ok = union_stats["max_invisible_duration_s"] <= config.max_invisible_duration_s + _EPS
                conditions[f"{tname}_max_invisible_duration"] = ok
                if not ok:
                    occ = union_stats["primary_occluder"]
                    reason_tags.append(f"{tname}:long_invisible({occ})")
                    failures.append(
                        {
                            "target": tname,
                            "condition": "max_invisible_duration",
                            "primary_occluder": occ,
                            "worst_camera": worst_cam,
                            "worst_step": worst_step,
                            "worst_phase": worst_phase,
                            "max_invisible_duration_s": union_stats["max_invisible_duration_s"],
                            "limit": config.max_invisible_duration_s,
                        }
                    )
            if config.max_abnormal_invisible_duration_s is not None:
                ok = (
                    union_stats["max_abnormal_invisible_duration_s"]
                    <= config.max_abnormal_invisible_duration_s + _EPS
                )
                conditions[f"{tname}_max_abnormal_invisible_duration"] = ok
                if not ok:
                    occ = union_stats["primary_occluder"]
                    reason_tags.append(f"{tname}:long_abnormal_occlusion({occ})")
                    failures.append(
                        {
                            "target": tname,
                            "condition": "max_abnormal_invisible_duration",
                            "primary_occluder": occ,
                            "worst_camera": worst_cam,
                            "worst_step": worst_step,
                            "worst_phase": worst_phase,
                            "max_abnormal_invisible_duration_s": union_stats[
                                "max_abnormal_invisible_duration_s"
                            ],
                            "limit": config.max_abnormal_invisible_duration_s,
                        }
                    )

    if config.max_arm_frame_occupancy is not None:
        ok = max_arm_occ <= config.max_arm_frame_occupancy + _EPS
        conditions["arm_frame_occupancy"] = ok
        if not ok:
            worst_arm_cam = max(per_camera_arm_occ, key=per_camera_arm_occ.__getitem__)
            reason_tags.append(f"lens_intrusion({worst_arm_cam})")
            failures.append(
                {
                    "target": None,
                    "condition": "arm_frame_occupancy",
                    "primary_occluder": "arm_body",
                    "worst_camera": worst_arm_cam,
                    "max_arm_frame_occupancy": max_arm_occ,
                    "limit": config.max_arm_frame_occupancy,
                }
            )

    values["amodal_render_fraction"] = float(np.mean(total_amodal_fracs))
    passed = all(conditions.values())
    reason = "ok" if passed else ";".join(reason_tags)
    return VisualCheckResult(
        passed=passed,
        reason=reason,
        conditions=conditions,
        values=values,
        diagnostics={
            "cameras": list(cameras),
            "max_arm_frame_occupancy_by_camera": per_camera_arm_occ,
            "targets": target_summaries,
            "failures": failures,
        },
    )


def verify_dataset_visibility(
    task: Task,
    build_result: tuple[Any, Any, dict[str, Any]],
    path: Path,
    config: VisualCheckConfig,
    *,
    filter_key: str | None = None,
) -> dict[str, Any]:
    """Replay every demo in ``path`` with visual validity checks and summarise."""
    meta = read_meta(path)
    names = list_demos(path, filter_key)
    if not names:
        raise ValueError(f"{path}: no demos to verify")
    cameras = config.cameras or tuple(task.cameras)
    model = build_result[0]
    tracker = VisualValidityTracker(model, config, cameras=cameras)
    rejections: list[dict[str, Any]] = []
    episodes_summary: list[dict[str, Any]] = []
    try:
        for name in names:
            try:
                arrays, _, demo = replay_file(task, build_result, path, name, meta, render=tracker)
                records = tracker.take()
            except ReplayError as exc:
                tracker.take()
                entry = {
                    "demo": name,
                    "seed": None,
                    "passed": False,
                    "reason": f"replay_error:{exc.reason}",
                    "values": {},
                    "failures": [{"condition": "replay", "reason": exc.reason, "step": exc.step}],
                }
                episodes_summary.append(entry)
                rejections.append(entry)
                continue
            result = evaluate_episode_visibility(
                records,
                config,
                control_dt=task.control_dt,
                phase_names=arrays.get("phase_name"),
            )
            entry = {
                "demo": name,
                "seed": demo["ep_meta"].get("seed"),
                "passed": result.passed,
                "reason": result.reason,
                "values": dict(result.values),
                "failures": list(result.diagnostics["failures"]),
            }
            episodes_summary.append(entry)
            if not result.passed:
                rejections.append(entry)
    finally:
        tracker.close()

    accepted = len(names) - len(rejections)
    return {
        "episodes": len(names),
        "accepted": accepted,
        "rejected": len(rejections),
        "pass_rate": accepted / len(names),
        "rejections": rejections,
        "episodes_summary": episodes_summary,
    }
