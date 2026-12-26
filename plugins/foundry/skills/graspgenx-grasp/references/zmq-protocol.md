# GraspGenX ZMQ protocol and lab30 deployment

Upstream reference: `NVlabs/GraspGenX`, `graspgenx/serving/zmq_server.py` and
`zmq_client.py` (main branch). Transport is ZMQ REQ/REP over TCP with msgpack
payloads and `msgpack_numpy.patch()` so numpy arrays travel natively. Any
unhandled server error is returned as `{"error": "<message>"}`; the skill
client raises that as `GraspGenXError`.

## Wire actions

| `action` | request (in addition to `action`) | reply |
| --- | --- | --- |
| `health` | — | `{"status": "ok"}` |
| `metadata` | — | `default_gripper`, `loaded_grippers`, `model`, ... |
| `infer` | `point_cloud` `(N, 3)` float32; `gripper_name`; `num_grasps`; `grasp_threshold`; `topk_num_grasps` | `grasps` `(K, 4, 4)` float32; `confidences` `(K,)` float32; `gripper_name`; `timing` |
| `infer_object` | `point_cloud`; `sweep_volume_params`; `planner` (`graspmoe` default or `diffusion`); `num_grasps` | `grasps`, `confidences`, `branch_tags`, `timing` (all generated grasps; threshold/top-k keys are rejected) |
| `infer_scene_depth` | `depth` `(H, W)` metres; `intrinsics` `(3, 3)`; `instance_mask`; `sweep_volume_params`; ... | per-instance scene reply |
| `infer_scene_pc` | `point_cloud`; `instance_mask`; `sweep_volume_params`; ... | per-instance scene reply |

Notes:

- `scripts/graspgenx_client.py` implements `health` and `infer` only; the
  other actions are listed for debugging with upstream tools.
- For `infer`, `grasp_threshold=-1.0` with `topk_num_grasps=-1` makes the
  server fall back to **top-k = 100**. Pass `topk_num_grasps = num_grasps` to
  keep every generated candidate (the skill client's default when
  `topk_num_grasps=None`).
- `sweep_volume_params` accepts a dict with `extents_open`, `offset_open`,
  `extents_mid`, `offset_mid`, `gripper_type` (0 `parallel_2f`, 1
  `revolute_2f`, 2 `revolute_3f`) and optional `fingertip_depth`, or a flat
  12-vector.
- Scene replies use parallel lists (`instance_ids`, `grasps`, `confidences`,
  `branch_tags`, `skipped_instance_ids`, `timing`) because integer map keys
  are not accepted by default msgpack decoding.

## Frames and units

- Points are in **metres**; returned grasps are in the frame of the input
  point cloud.
- Every `(4, 4)` pose is the **gripper-base** pose: `+Z` approach along the
  fingers, `+X` closing direction (canonical frame from the gripper config).
- AIRBOT Play + G2 (`airbot_g2`): the plugin's `tcp` site is `g2_base_link` +
  `(0, 0, 0.145) m` with the same orientation, so
  `T_tcp = T_grasp @ translate(0, 0, 0.145)`.
- `references/airbot_g2_config.json` is the user-reviewed G2 config:
  open sweep extents `(0.0732, 0.0610, 0.0815)` at offset `(0, 0, 0.115)`,
  half-open extents `(0.0366, 0.0610, 0.0815)` at the same offset,
  `parallel_2f`, joints `0.0366` open / `0.0` closed.

## lab30 deployment (verified 2026-12-21)

- Machine: lab30 (RTX 5090 32 GB, 128 CPU cores, about 2 GB VRAM while
  serving), reached as `ssh lab30-jump` (direct `ssh lab30` times out).
- Repo: `/opt/data/private/isaaclab/graspgen-probe/GraspGenX`; uv is
  `../bin/uv`; venv `.venv` (Python 3.11.18, torch 2.14.1+cu130).
- Checkpoints: `ext/graspgenx_checkpoints/release`. Gripper descriptions:
  `ext/gripper_descriptions/gripper_descriptions/assets/x_grippers/` (contains
  the reviewed `airbot_g2/`).
- Start the server from the repo root, bound to localhost:

  ```bash
  .venv/bin/python client-server/graspgenx_server.py \
      --config ext/graspgenx_checkpoints/release \
      --assets_dir assets --host 127.0.0.1 --port 5556 \
      --default_gripper piper_hand
  ```

  The server is not auto-started; restart it after a lab30 rebuild. The first
  request with `gripper_name="airbot_g2"` loads and caches that gripper.
- From the Mac, forward the port and point the client at the local end:

  ```bash
  ssh -N -L 5566:127.0.0.1:5556 lab30-jump
  # config: {"host": "127.0.0.1", "port": 5566}
  # or env: GRASPGENX_HOST=127.0.0.1 GRASPGENX_PORT=5566
  ```

- The server has no authentication: keep it on localhost and use SSH
  forwarding.
