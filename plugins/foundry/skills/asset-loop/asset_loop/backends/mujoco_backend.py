import mujoco
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from .. import assembly, mj_test, probes, scene_io
from .base import BackendAdapter


class MujocoBackend(BackendAdapter):
    checks = ("rigid_body", "collision_probes", "table", "table_2ms", "tilt_30", "tilt_30_1ms")

    def evaluate(self, sample):
        row = sample.row
        asset, scene = assembly.split_asset(sample)
        row.update(asset=sample.relative(asset), scene=sample.relative(scene))
        model = sample.model = mujoco.MjModel.from_xml_path(str(scene))
        valid = model.nbody == len(sample.links) + 1
        for i, props in enumerate(sample.link_props.values()):
            bid = model.body(f"link_{i}" if i else "object").id
            rotation = Rotation.from_quat(np.roll(model.body_iquat[bid], -1)).as_matrix()
            inertia = rotation @ np.diag(model.body_inertia[bid]) @ rotation.T
            valid &= all(np.allclose(actual, props[key], rtol=1e-5, atol=1e-11)
                         for key, actual in (("mass", model.body_mass[bid]),
                                             ("center_mass", model.body_ipos[bid]), ("inertia", inertia)))
        row["rigid_body"] = dict(pass_=valid, mass_kg=float(model.body_mass.sum()))
        if sample.joints:
            row["joint_sweep"] = mj_test.joint_sweep(asset)
        row["collision_probes"] = probes.evaluate(sample)
        row["table"] = mj_test.test(model)
        row["tilt_30_1ms"] = mj_test.test(model, tilt=True)
        model.opt.timestep = .002
        row["table_2ms"] = mj_test.test(model)
        row["tilt_30"] = mj_test.test(model, tilt=True)
        model.opt.timestep = .001
        if sample.render:
            target = sample.root / "frames" / (row["id"] + ".png")
            frames = scene_io.render(model, sample.parts, target, sample.multiview)
            row["views"] = {k: sample.relative(v) for k, v in frames.items()}
            if sample.joint_poses and sample.joints:
                poses = scene_io.render_poses(model, sample.parts, target, sample.joint_poses, sample.multiview)
                row["pose_views"] = {label: {k: sample.relative(v) for k, v in views.items()}
                                     for label, views in poses.items()}
            row["frame"] = next(iter(row["views"].values()))
            with Image.open(next(iter(frames.values()))) as image:
                row["image_std"] = float(np.asarray(image.convert("RGB"), dtype=float).std())
