"""简单的 NPZ + JSON 轨迹记录/重放；仅校验轨迹一致性，不判断任务成功。"""

import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np

STATE_SPEC = mujoco.mjtState.mjSTATE_INTEGRATION


def model_hash(model):
    """SHA-256(编译后 MJB)，包含场景、网格、求解器参数及 keyframe。"""
    buffer = np.empty(mujoco.mj_sizeModel(model), dtype=np.uint8)
    mujoco.mj_saveModel(model, buffer=buffer)
    return hashlib.sha256(buffer.tobytes()).hexdigest()


def integration_state(model, data):
    state = np.empty(mujoco.mj_stateSize(model, STATE_SPEC), dtype=np.float64)
    mujoco.mj_getState(model, data, state, STATE_SPEC)
    return state


class Recorder:
    """每条 episode 新建一个实例；start 在首次 mj_step 前，append 在每步后。"""

    def __init__(self, model):
        self.model = model
        self.ctrl, self.states, self.qpos, self.qvel = [], [], [], []

    def start(self, data):
        self.initial_state = integration_state(self.model, data)
        self.initial_qpos = data.qpos.copy()
        self.initial_qvel = data.qvel.copy()

    def append(self, data):
        # 本专家在 mj_step 内不修改 ctrl；此处记录的是刚执行的输入。
        self.ctrl.append(data.ctrl.copy())
        self.states.append(integration_state(self.model, data))
        self.qpos.append(data.qpos.copy())
        self.qvel.append(data.qvel.copy())

    def arrays(self):
        return {
            "initial_qpos": self.initial_qpos,
            "initial_qvel": self.initial_qvel,
            "initial_state": self.initial_state,
            "ctrl": np.asarray(self.ctrl),
            "state": np.asarray(self.states),
            "qpos": np.asarray(self.qpos),
            "qvel": np.asarray(self.qvel),
        }

    def save(self, stem, seed):
        stem = Path(stem)
        stem.parent.mkdir(parents=True, exist_ok=True)
        npz_path, json_path = stem.with_suffix(".npz"), stem.with_suffix(".json")
        np.savez_compressed(npz_path, **self.arrays())
        metadata = {
            "format_version": 1,
            "seed": int(seed),
            "mujoco_version": mujoco.__version__,
            "model_hash": model_hash(self.model),
            "model_hash_kind": "sha256_compiled_mjb",
            "state_spec": int(STATE_SPEC),
            "dimensions": [self.model.nq, self.model.nv, self.model.nu],
            "steps": len(self.ctrl),
            "timestep": float(self.model.opt.timestep),
            "npz": npz_path.name,
        }
        json_path.write_text(json.dumps(metadata, indent=2) + "\n")
        return json_path


def replay_episode(model, manifest_path, threshold):
    """从初始积分状态起只执行保存的 ctrl，逐物理步比较，不回灌专家状态。

    返回 accepted、拒绝原因及最大绝对误差；头部校验不符时不开始仿真。
    NPZ/JSON 是一致性检查格式，不是对抗恶意联合篡改的签名格式。
    """
    if not np.isfinite(threshold) or threshold <= 0:
        raise ValueError("threshold 必须为有限正数")
    manifest_path = Path(manifest_path)
    metadata = json.loads(manifest_path.read_text())

    def reject(reason):
        return {"accepted": False, "reason": reason, "steps_compared": 0,
                "max_error": None}

    if metadata.get("format_version") != 1 or metadata.get("state_spec") != int(STATE_SPEC):
        return reject("unsupported_format")
    if metadata.get("mujoco_version") != mujoco.__version__:
        return reject("mujoco_version_mismatch")
    if metadata.get("model_hash_kind") != "sha256_compiled_mjb" or metadata.get("model_hash") != model_hash(model):
        return reject("model_hash_mismatch")
    if metadata.get("dimensions") != [model.nq, model.nv, model.nu]:
        return reject("dimension_mismatch")
    if metadata.get("timestep") != float(model.opt.timestep):
        return reject("timestep_mismatch")
    steps = metadata.get("steps")
    if not isinstance(steps, int) or steps <= 0 or not isinstance(metadata.get("seed"), int):
        return reject("invalid_metadata")
    expected_shapes = {
        "initial_qpos": (model.nq,), "initial_qvel": (model.nv,),
        "initial_state": (mujoco.mj_stateSize(model, STATE_SPEC),),
        "ctrl": (steps, model.nu),
        "state": (steps, mujoco.mj_stateSize(model, STATE_SPEC)),
        "qpos": (steps, model.nq), "qvel": (steps, model.nv),
    }
    with np.load(manifest_path.parent / metadata["npz"], allow_pickle=False) as archive:
        if not set(expected_shapes).issubset(archive.files):
            return reject("missing_arrays")
        arrays = {name: archive[name] for name in expected_shapes}
    for name, shape in expected_shapes.items():
        if arrays[name].shape != shape:
            return reject("array_shape_mismatch:" + name)
        if arrays[name].dtype != np.float64 or not np.isfinite(arrays[name]).all():
            return reject("invalid_array:" + name)

    data = mujoco.MjData(model)
    mujoco.mj_setState(model, data, arrays["initial_state"], STATE_SPEC)
    if not (np.array_equal(data.qpos, arrays["initial_qpos"])
            and np.array_equal(data.qvel, arrays["initial_qvel"])):
        return reject("initial_state_mismatch")
    # 不额外 mj_forward：mj_step 自己计算；保留记录的 warm-start 等输入。
    state = np.empty_like(arrays["initial_state"])
    max_state = max_qpos = max_qvel = 0.0
    first_error_step = None
    for index, ctrl in enumerate(arrays["ctrl"]):
        data.ctrl[:] = ctrl
        mujoco.mj_step(model, data)
        mujoco.mj_getState(model, data, state, STATE_SPEC)
        if not np.isfinite(state).all():
            return {"accepted": False, "reason": "nonfinite_replay",
                    "steps_compared": index + 1, "max_error": None}
        state_error = float(np.max(np.abs(state - arrays["state"][index])))
        qpos_error = float(np.max(np.abs(data.qpos - arrays["qpos"][index])))
        qvel_error = float(np.max(np.abs(data.qvel - arrays["qvel"][index])))
        max_state = max(max_state, state_error)
        max_qpos = max(max_qpos, qpos_error)
        max_qvel = max(max_qvel, qvel_error)
        if first_error_step is None and max(state_error, qpos_error, qvel_error) >= threshold:
            first_error_step = index + 1
    error = max(max_state, max_qpos, max_qvel)
    return {
        "accepted": error < threshold,
        "reason": "ok" if error < threshold else "state_error_exceeds_threshold",
        "steps_compared": steps,
        "first_error_step": first_error_step,
        "max_error": error,
        "max_state_error": max_state,
        "max_qpos_error": max_qpos,
        "max_qvel_error": max_qvel,
    }
