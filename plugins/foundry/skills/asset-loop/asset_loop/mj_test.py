import math
import mujoco


def test(model, tilt=False):
    data = mujoco.MjData(model)
    body = 1 if model.nbody >= 2 else -1
    floor = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
    if body < 0 or floor < 0:
        return {"pass": False, "reason": "Missing rigid body or floor geom"}

    joint = int(model.body_jntadr[body])
    if joint < 0 or model.jnt_type[joint] != mujoco.mjtJoint.mjJNT_FREE:
        return {"pass": False, "reason": "Asset requires a freejoint"}
    dof = int(model.jnt_dofadr[joint])
    if tilt:
        address = int(model.jnt_qposadr[joint])
        half = math.radians(15)
        data.qpos[address+3:address+7] = (math.cos(half), math.sin(half), 0, 0)
        mujoco.mj_forward(model, data)
        # Use compiled hull vertices to set a 12 mm release clearance.
        import numpy as np
        heights = []
        for gid in range(model.ngeom):
            if model.geom_bodyid[gid] >= body and model.geom_group[gid] == 3:
                mesh = model.geom_dataid[gid]
                start = model.mesh_vertadr[mesh]
                vertices = model.mesh_vert[start:start + model.mesh_vertnum[mesh]]
                heights.append(data.geom_xpos[gid, 2] + np.min(vertices @ data.geom_xmat[gid, 6:]))
        data.qpos[address+2] += .012 - min(heights)
    steps = round(1.0 / float(model.opt.timestep))
    finite = dict.fromkeys(("qpos", "qvel", "qacc", "contacts"), True)
    penetration = 0.0

    def sample():
        nonlocal penetration
        for name in ("qpos", "qvel", "qacc"):
            finite[name] &= all(
                math.isfinite(float(value)) for value in getattr(data, name)
            )
        for contact in data.contact[:data.ncon]:
            distance = float(contact.dist)
            if math.isfinite(distance):
                penetration = max(penetration, -distance)
            else:
                finite["contacts"] = False
        return all(finite.values())

    mujoco.mj_forward(model, data)
    origin = tuple(float(value) for value in data.xpos[body])
    for tick in range(2 * steps):
        if not sample():
            break
        if not tilt and tick == steps:
            data.qvel[dof] = 0.08
        mujoco.mj_step(model, data)

    if sample():
        mujoco.mj_forward(model, data)
        sample()

    metrics = {
        "max_contact_penetration_m": penetration,
        "final_tilt_deg": None,
        "drift_m": None,
        "final_speed_m_s": None,
    }
    floor_contact = False
    if all(finite.values()):
        cosine = float(data.xmat[body, 8])
        metrics["final_tilt_deg"] = (
            math.degrees(math.acos(max(-1.0, min(1.0, cosine))))
            if math.isfinite(cosine) else None
        )
        metrics["drift_m"] = math.hypot(
            float(data.xpos[body, 0]) - origin[0],
            float(data.xpos[body, 1]) - origin[1],
        )
        metrics["final_speed_m_s"] = math.hypot(
            *map(float, data.qvel[dof:dof + 3])
        )
        if model.nbody > 2:
            # Compare link COM speeds in m/s even for rotary joints.
            import numpy as np
            for link in range(1, model.nbody):
                velocity = np.zeros(6)
                mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_BODY, link, velocity, 0)
                metrics["final_speed_m_s"] = max(metrics["final_speed_m_s"], float(np.linalg.norm(velocity[3:])))
        for contact in data.contact[:data.ncon]:
            first, second = int(contact.geom1), int(contact.geom2)
            if first < 0 or second < 0:
                continue
            floor_contact |= bool(
                contact.dist <= 0
                and (
                    (first == floor and model.geom_bodyid[second] >= body)
                    or (second == floor and model.geom_bodyid[first] >= body)
                )
            )

    finite["metrics"] = all(
        value is not None and math.isfinite(value)
        for value in metrics.values()
    )
    metrics = {
        name: value if value is not None and math.isfinite(value) else None
        for name, value in metrics.items()
    }
    limits = {
        "max_contact_penetration_m": 0.002,
        "final_tilt_deg": 10.0,
        "drift_m": 0.05,
        "final_speed_m_s": 0.05,
    }
    reasons = []
    if not all(finite.values()):
        reasons.append("Non-finite state or metrics")
    if any(warning.number for warning in data.warning):
        reasons.append("MuJoCo warning")
    if not math.isfinite(data.time) or abs(data.time - 2.0) > 1e-6:
        reasons.append("Simulation did not complete two seconds")
    simulation_ok = not reasons
    if not floor_contact:
        reasons.append("No final floor contact")
    for name, limit in limits.items():
        if metrics[name] is not None and metrics[name] > limit:
            reasons.append(f"{name} exceeds {limit}")

    return {
        **metrics,
        "simulation_ok": simulation_ok,
        "timestep": float(model.opt.timestep),
        "release_deg": 30 if tilt else 0,
        "finite_checks": finite,
        "floor_contact": floor_contact,
        "limits": limits,
        "pass": not reasons,
        "reason": "; ".join(reasons) if reasons else "ok",
    }



def joint_sweep(asset_path):
    """Fixed-root computed torque tracking. Only reset positions between trials."""
    import numpy as np

    model = mujoco.MjModel.from_xml_path(str(asset_path))
    if not model.njnt or model.njnt != model.nv or not model.jnt_limited.all():
        return dict(pass_=False, reason="Expected limited scalar joints on a fixed root")
    model.opt.timestep = dt = .001
    lower, upper = model.jnt_range.T
    home = np.clip(model.qpos0, lower, upper)
    results = {}
    for i in range(model.njnt):
        data = mujoco.MjData(model)
        data.qpos[:] = home
        mujoco.mj_forward(model, data)
        name = model.joint(i).name
        span = upper[i] - lower[i]
        tolerance = .02 * span
        target = home.copy()
        speed = np.zeros_like(target)
        endpoints = []
        peak = 0.
        for end in (lower[i], upper[i], lower[i]):
            start = target[i]
            steps = max(600, int(abs(end-start) / (1.5 if model.jnt_type[i] == mujoco.mjtJoint.mjJNT_HINGE else .25) / dt))
            for tick in range(steps + 300):
                t = min(1., (tick+1) / steps)
                target[i] = start + (end-start)*t**3*(10-15*t+6*t*t)
                speed[i] = (end-start)*30*t*t*(1-t)**2/(dt*steps)
                acc = 3600*(target-data.qpos) + 120*(speed-data.qvel)
                mujoco.mj_mulM(model, data, data.qfrc_applied, acc)
                data.qfrc_applied[:] += data.qfrc_bias - data.qfrc_passive
                mujoco.mj_step(model, data)
                if (any(w.number for w in data.warning) or
                        not all(np.isfinite(v).all() for v in (data.qpos, data.qvel, data.qacc, data.xpos))
                        or np.any(abs(data.qpos-target) > 2*(upper-lower))):
                    return dict(pass_=False, joint=name, reason="Warning, nonfinite state or runaway")
                for c in data.contact:
                    a, b = model.geom_bodyid[c.geom]
                    if model.body_parentid[a] != b and model.body_parentid[b] != a:
                        peak = max(peak, -float(c.dist))
            endpoints.append(float(data.qpos[i]))
        reached = np.allclose(endpoints, [lower[i], upper[i], lower[i]], atol=tolerance, rtol=0)
        results[name] = dict(pass_=bool(reached and peak <= .002), endpoints=endpoints,
                             range=model.jnt_range[i].tolist(), penetration_m=peak)
    return dict(pass_=all(v["pass_"] for v in results.values()), joints=results)
