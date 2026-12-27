# GraspGenX TCP Pose Diversity (`graspgenx.py`)

`scripts/graspgenx.py` wraps the existing `graspgenx-grasp` skill client
(`plugins/foundry/skills/graspgenx-grasp/scripts/graspgenx_client.py`, loaded
through `sys.path`; no code is copied) to sample a small, diverse set of
**TCP grasp poses** from a deployed GraspGenX service. Candidates are not
executability guarantees (see below).

Requirements: `numpy`, `pyzmq`, `msgpack`, `msgpack-numpy` (same as
`graspgenx-grasp`). No GPU, model weights or local GraspGenX install is
needed on the client side.

## Configuration

The service must already be configured for `graspgenx_client`; nothing is
assumed by default:

1. environment variables `GRASPGENX_HOST` and `GRASPGENX_PORT` (both set), or
2. `$XDG_CONFIG_HOME/graspgenx/config.json` (default
   `~/.config/graspgenx/config.json`) containing
   `{"host": "127.0.0.1", "port": 5566}`.

On lab30 the server listens on `127.0.0.1:5556`; from a Mac forward it with
`ssh -N -L 5566:127.0.0.1:5556 lab30-jump` and point the config at the local
port. See `graspgenx-grasp/references/zmq-protocol.md` for server startup and
protocol details.

## API

```python
import sys
sys.path.insert(0, "<plugin>/skills/diversity/scripts")
import graspgenx

st = graspgenx.status()  # Status(configured, reachable, host, port, message)
if not st.reachable:
    print(st.message)
    # fall back to the task's existing grasp strategy
```

### `status(timeout_ms=1500) -> Status`

Pass-through of `graspgenx_client.status`: a short health probe that never
raises. `configured=False` means no valid host/port; `reachable=False` means
a configured server did not answer `health`. `message` names what is missing
or unreachable.

### `available(timeout_ms=1500) -> bool`

Convenience for `status(timeout_ms=timeout_ms).reachable`. Never raises.

### `sample_tcp_grasp_poses(...) -> tuple[np.ndarray, np.ndarray]`

```python
poses, confidences = graspgenx.sample_tcp_grasp_poses(
    point_cloud_m,          # (N, 3) float, metres, workspace frame
    gripper_name="airbot_g2",
    *,
    rng,                    # np.random.Generator
    num=1000,               # num_grasps sent to the server
    top_k=16,               # maximum returned candidates
    min_confidence=0.7,     # keep only confidence >= this
    tcp_offset_m=0.145,     # gripper base -> TCP along local +Z
)
```

Returned values:

- `poses`: `(M, 4, 4)` float64 homogeneous **TCP** poses in the same frame as
  `point_cloud_m`, `0 <= M <= top_k`, in farthest-point selection order.
- `confidences`: `(M,)` float64, the server's confidence for each pose.

Processing:

1. Calls `infer(point_cloud_m, gripper_name, num_grasps=num)` on the
   `graspgenx-grasp` client and keeps candidates with
   `confidence >= min_confidence`.
2. Converts each **gripper-base** pose (`+Z` along the approach/fingers) to a
   TCP pose: `T_tcp = T_grasp @ translate(0, 0, tcp_offset_m)` (translation
   shifted along the pose's local `+Z`, rotation unchanged). The default
   `0.145 m` matches AIRBOT Play + G2 (`airbot_g2`).
3. Deduplicates: a candidate whose TCP position is within `5 mm` **and**
   orientation within `5 deg` of an already-kept pose is dropped, keeping the
   highest-confidence pose of each cluster (`DEDUPE_POS_TOL_M`,
   `DEDUPE_ROT_TOL_RAD`).
4. If more than `top_k` remain, selects `top_k` by deterministic
   farthest-point sampling over the pose distance
   `||t1 - t2|| + 0.05 m/rad * angle(R1, R2)`
   (`ROT_DISTANCE_SCALE_M`). `rng` picks the first index; the rest follow the
   farthest-point rule. The same `rng` state gives the same result. If at
   most `top_k` remain, all kept candidates are returned in
   confidence-descending order.

Degradation: if GraspGenX is unconfigured, unreachable or returns an error,
the function returns empty float64 arrays (`(0, 4, 4)` and `(0,)`) and does
**not** raise. Call `status()` to distinguish an unavailable service from
"no candidate met the threshold" and decide the fallback. Callers may check
`available()` first or simply treat empty results as "no grasp candidates".

### `infer_tcp_grasp_poses(...) -> tuple[np.ndarray, np.ndarray]`

```python
poses, confidences = graspgenx.infer_tcp_grasp_poses(
    point_cloud_m,          # (N, 3) float, metres, workspace frame
    gripper_name="airbot_g2",
    *,
    num=1000,               # num_grasps sent to the server
    top_k=None,             # optional truncation after client-side sort
    tcp_offset_m=0.145,
    timeout_ms=60000,
)
```

Returns **all** server candidates converted to TCP poses (same frame as the
point cloud), sorted by descending confidence. Unlike `sample_tcp_grasp_poses`
it does not swallow errors: unconfigured/unreachable/error replies raise
`GraspGenXError`. It requests the full `num_grasps` list
(`topk_num_grasps=None` on the wire); `top_k` only slices client-side.

### Geometry helpers

- `pose_features(tcp_poses, can_pos, can_yaw_rad=0.0) -> dict[str, np.ndarray]`:
  per-pose `pitch_deg` (90 = top-down, 0 = side, negative = from below),
  `azimuth_approach_deg`, `toward` (approach dot direction to can centre),
  `radial_m`, `zrel_m`, `closing_x_z`, `approach_z`, expressed relative to an
  upright can centred at `can_pos` rotated by `can_yaw_rad`.
- `pose_filter_mask(features, *, min_pitch_deg=80, min_toward=0.3,
  max_radial_m=0.03, max_abs_zrel_m=0.065, max_abs_closing_x_z=0.5) -> mask`:
  combines the pose thresholds used by the can sampler.
- `pregrasp_pose(tcp_pose, offset_m=0.10) -> (4, 4)`: shifts the TCP pose along
  its local `-Z` (approach axis) — the pre-grasp used for IK validation.
- `slerp_rotation(r_a, r_b, t)`, `rotation_to_quaternion(r)`,
  `quaternion_to_rotation(q)`, `rotation_z(angle)`: pure-numpy orientation
  helpers (`[w, x, y, z]` quaternions).
- `sample_surface_points(vertices, faces, count, rng) -> (count, 3)`: uniform
  area-weighted samples on a triangle mesh.

### Service caveats

- **Stochastic server, no usable seed.** The same point cloud returns
  different candidates on every call; `"seed"` in the payload is ignored.
  Choose a candidate with a deterministic client `rng` seeded from
  `(seed, attempt, TAG)`, then store the chosen pose in
  `scene["diversity"]["graspgenx"]` so the episode is fixed. Replay uses the
  stored controls/states and does not query the server.
- **`topk_num_grasps < 64` is buggy** (wrong count, unsorted, slower) and
  `-1` falls back to 100 candidates. Always request `num_grasps` normally and
  filter client-side; `infer_tcp_grasp_poses` does this.
- **Input frame == output frame.** Transform the mesh point cloud with the
  object pose into the scene frame (or keep both local).
- **Early stopping.** Full validation of 1000 candidates takes ~25 s; stop once
  a small pool (8–16) of executable candidates has been validated. With
  `min_pitch_deg=80` and the pose filters above, the airbot_can probe finds
  ~16–28 fully executable top-down candidates per seed and validation early
  stops after ~40–80 candidates (< 1 s).

## Candidates are not executability

Confidence is not executability. High-confidence candidates can fail IK, be
in collision, or knock an object over in simulation (in a can probe, several
high-confidence side grasps pushed the can over). Validate every pose through
the task's IK, collision, physics/replay and frozen-verifier checks before
using it for data collection; keep only candidates that pass.

## Using it in a task

```python
import numpy as np
import graspgenx

def sample_grasp_variants(point_cloud_m, seed, attempt):
    if not graspgenx.available():
        return []  # task falls back to its existing grasp strategy
    rng = np.random.default_rng([seed, attempt, 0x6772])  # script-specific TAG
    poses, confidences = graspgenx.sample_tcp_grasp_poses(
        point_cloud_m, "airbot_g2", rng=rng, top_k=16
    )
    return [p for p in poses if task_ik_and_collision_ok(p)]
```

- Build `point_cloud_m` from object geometry or segmented points in metres.
- Seed `rng` from `(seed, attempt)` for reproducible episodes.
- Record the chosen candidate (and its confidence) in the episode variant.

## airbot_can integration (`graspgenx_task.py` + `task.py`)

The reference example implements the full funnel in
`plugins/foundry/skills/data-flywheel/references/examples/airbot_can/graspgenx_task.py`:

```python
import graspgenx_task
from diversity import wrap_task

sampler = graspgenx_task.make_sampler(asset_dir)  # caches the 3000-point can mesh cloud
spec = {"graspgenx": dict(graspgenx_task.DEFAULT_CONFIG)}
task = wrap_task(base_task, spec, attempt=0, external_samplers={"graspgenx": sampler})
data, scene = task.initialize(model, robot, properties, seed)
```

- `DEFAULT_CONFIG`: `gripper_name="airbot_g2"`, `num_grasps=1000`,
  `min_confidence=0.7`, `min_pitch_deg=80.0`, `pregrasp_offset_m=0.10`,
  `max_radial_m=0.03`, `max_abs_zrel_m=0.065`, `min_toward=0.3`,
  `min_clearance_m=0.0`, `ik_residual_max=1e-3`, `point_count=3000` (unknown
  keys raise `ValueError`). The closing-axis constraint `|closing_x_z| <= 0.5`
  is a fixed sampler constant.
- Funnel: confidence -> pose features -> grasp IK path (home -> pregrasp with
  10 SLERP waypoints -> 5 descend waypoints) -> gripper/robot clearance at
  pregrasp and grasp -> place path IK (vertical lift 0.10 m -> transfer ->
  lower with 10 waypoints per segment) -> place clearance. It raises
  `RuntimeError` when the service is unreachable, returns no candidates, or
  no candidate survives validation; it never returns a silent empty variant.
- Early stops at `TARGET_VALIDATED = 12` accepted candidates, then picks one
  with `np.random.default_rng([seed, attempt, TAG])`.
- Variant fields (JSON-serializable): `kind: "graspgenx"`, `tcp_pose` (4x4
  world frame), `approach` (unit 3-vector), `confidence`, `pitch_deg`,
  `pregrasp_offset_m`, `tcp_position_m`, `pregrasp_position_m`,
  `candidate_index`, `candidate_rank`, `n_candidates`, `n_above_confidence`,
  `n_pose_filtered`, `n_checked`, `n_validated`, `pool_size`, `rejections`,
  `features`, `validation`, `can_pose`, `point_cloud`.
- `task.py` `expert()` reads `scene["diversity"]["graspgenx"]` and applies the
  geometry adjustment first (9 nominal phases, positions only), then
  `mimicgen.transform`, then `adatempo.retime`. `approach` SLERPs the TCP
  rotation from `robot.rotation` to `R_grasp` and `descend` through `settle`
  hold `R_grasp` (no rotation back to home; the probe showed that drops
  retreat IK from ~100% to ~40%). Place carries the TCP-to-can XY
  eccentricity at `z = tcp_z + 0.002`; lift/transfer heights are `+0.10 m`.
  Without a `graspgenx` variant the schedule and orientation calls are
  byte-for-byte the baseline; `transform_fn` (failed demos) ignores diversity.

The `graspgenx` arm is part of the 6-arm diversity ablation (`baseline`,
`adatempo`, `mimicgen`, `both`, `graspgenx`, `all`).

## Tests

Offline tests use an in-process fake ZMQ server (no service, GPU or model):

```bash
uv run --no-project --with pytest --with numpy --with pyzmq \
    --with msgpack --with msgpack-numpy \
    python -m pytest plugins/foundry/skills/diversity/scripts/test_graspgenx.py -q
```

`airbot_can/test_graspgenx_task.py` covers the sampler funnel and expert
integration with monkeypatched inference (model tests are skipped when the
cached SimReady can asset is absent).
