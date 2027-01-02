"""Optional DexJoCo Panda rim pinch. Use panda_hand.xml and a generated asset.xml.

The local model has a passive finger tendon. Add a bounded motor in memory.
Only arm torques and tendon force are controlled. The mug is a free body.
"""
import sys, os, json, numpy as np, mujoco, xml.etree.ElementTree as ET
from scipy.spatial.transform import Rotation as Rot, Slerp


def trial(robot_xml, asset_xml):
    pp, ap = map(os.path.abspath, (robot_xml, asset_xml))
    root = ET.parse(pp).getroot()
    c = root.find('compiler')
    c.set('meshdir', os.path.join(os.path.dirname(pp), c.get('meshdir', '.')))
    ET.SubElement(root.find(".//body[@name='hand']"), 'site', name='pinch', pos='0 0 .103', size='.001')
    ET.SubElement(root.find('actuator'), 'motor', name='fingers_actuator', tendon='split', ctrlrange='-40 40')
    ET.SubElement(root.find('worldbody'), 'geom', name='table', type='plane', size='2 2 0.1')
    spec = mujoco.MjSpec.from_string(ET.tostring(root, encoding='unicode'))
    ad = os.path.dirname(ap)
    ch = mujoco.MjSpec.from_file(ap)
    ch.meshdir = os.path.join(ad, ch.meshdir or '')
    for a in list(ch.meshes) + list(ch.textures):
        if a.file and (not os.path.isabs(a.file)):
            a.file = os.path.join(ch.meshdir, a.file)
    dm = json.load(open(os.path.join(ad, 'metadata.json')))['dimensions']
    W, D, H = (dm['body_width_m'], dm['body_depth_m'], dm['height_m'])
    mb = ch.worldbody.first_body()
    mname = 'mug_' + mb.name
    mb.add_freejoint()
    zg = H - 0.014
    fr = spec.worldbody.add_frame(pos=[0.5, 0, 0.001])
    spec.attach(ch, prefix='mug_', frame=fr)
    spec.option.timestep = 0.001
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    m = spec.compile()
    d = mujoco.MjData(m)
    d2 = mujoco.MjData(m)
    dt = m.opt.timestep
    jid = [m.joint(f'joint{i}').id for i in range(1, 8)]
    qa = m.jnt_qposadr[jid]
    va = m.jnt_dofadr[jid]
    lo, hi = m.jnt_range[jid].T
    arm = [m.actuator(f'actuator{i}').id for i in range(1, 8)]
    ga = m.actuator('fingers_actuator').id
    sid = m.site('pinch').id
    mug = m.body(mname).id
    l0 = m.body('link0').id
    tab = m.geom('table').id
    rid = m.body_rootid[m.geom_bodyid]
    mg = set(np.where(rid == mug)[0])
    pads = {i: side[0] for side in ('left', 'right') for i in np.flatnonzero(m.geom_bodyid == m.body(side + '_finger').id)}
    Kp = np.array([800, 800, 800, 800, 300, 200, 80.0])
    Kd = np.array([60, 60, 60, 60, 25, 15, 6.0])
    tl = np.array([87] * 4 + [12] * 3)
    home = np.array([0, -0.4, 0, -2.4, 0, 2.0, 0.785])
    d.qpos[qa] = home
    d.qpos[7:9] = 0.04
    mujoco.mj_forward(m, d)
    jp = np.zeros((3, m.nv))
    jr = np.zeros((3, m.nv))

    def ik(p, R, q, it=3):
        for _ in range(it):
            d2.qpos[qa] = q
            mujoco.mj_fwdPosition(m, d2)
            e = np.r_[p - d2.site_xpos[sid], (Rot.from_matrix(R) * Rot.from_matrix(d2.site_xmat[sid].reshape(3, 3)).inv()).as_rotvec()]
            mujoco.mj_jacSite(m, d2, jp, jr, sid)
            J = np.r_[jp, jr][:, va]
            dq = J.T @ np.linalg.solve(J @ J.T + 0.0001 * np.eye(6), e) + (np.eye(7) - np.linalg.pinv(J) @ J) @ (0.05 * (home - q))
            q = np.clip(q + dq, lo, hi)
        return q
    Rc = d.site_xmat[sid].reshape(3, 3).copy()
    ax = 1
    y = np.zeros(3)
    y[ax] = 1 if Rc[ax, 1] >= 0 else -1
    z = np.array([0, 0, -1.0])
    Rd = np.column_stack([np.cross(y, z), y, z])
    S = {'pc': d.site_xpos[sid].copy(), 'R': Rc, 'qd': home.copy()}
    M = {'max_arm_mug_contacts': 0, 'max_arm_table_contacts': 0}

    def cs():
        L = Rr = 0
        F = 0.0
        bad = tb = 0
        for i in range(d.ncon):
            k = d.contact[i]
            g1, g2 = (k.geom1, k.geom2)
            if g1 in mg or g2 in mg:
                o = g2 if g1 in mg else g1
                if o in pads:
                    f = np.zeros(6)
                    mujoco.mj_contactForce(m, d, i, f)
                    F += abs(f[0])
                    if f[0] < 0.01:
                        continue
                    L |= pads[o] == 'l'
                    Rr |= pads[o] == 'r'
                elif rid[o] == l0:
                    bad += 1
            elif tab in (g1, g2) and rid[g1 + g2 - tab] == l0:
                tb += 1
        return (bool(L), bool(Rr), F, bad, tb)

    def run(p1, T, grip):
        p0 = S['pc']
        sl = Slerp([0, 1], Rot.from_matrix([S['R'], Rd]))
        n = int(T / dt)
        for k in range(n):
            if k % 10 == 0:
                s = min(1, (k + 10) / n)
                s = s * s * (3 - 2 * s)
                S['qd'] = ik(p0 + s * (p1 - p0), sl(s).as_matrix(), S['qd'])
            d.ctrl[arm] = np.clip(d.qfrc_bias[va] + Kp * (S['qd'] - d.qpos[qa]) - Kd * d.qvel[va], -tl, tl)
            d.ctrl[ga] = np.clip((0.023 if grip == 0 else 0) - d.qpos[7], -0.01, 0.01) * 2000 - 20 * d.qvel[7]
            mujoco.mj_step(m, d)
            if k % 20 == 0:
                r = cs()
                M['max_arm_mug_contacts'] = max(M['max_arm_mug_contacts'], r[3])
                M['max_arm_table_contacts'] = max(M['max_arm_table_contacts'], r[4])
        S['pc'] = np.array(p1, float)
        S['R'] = Rd
    run(S['pc'], 0.5, 0)
    m0 = d.xpos[mug].copy()
    gr = np.array([m0[0], m0[1] + D * 0.46, zg])
    up = np.array([0, 0, 0.08])
    tr = np.array([0, 0.05, 0])
    run(gr + [0, 0, 0.15], 2.5, 0)
    run(gr, 1.5, 0)
    run(gr, 1.0, 255)
    zc = d.xpos[mug][2]
    run(gr + up, 1.5, 255)
    run(gr + up, 0.5, 255)
    L, R, F, _, _ = cs()
    lift = float(d.xpos[mug][2] - zc)
    run(gr + up + tr, 1.5, 255)
    Lt, Rt, _, _, _ = cs()
    run(gr + tr + [0, 0, 0.003], 1.5, 255)
    run(gr + tr + [0, 0, 0.003], 1.0, 0)
    run(gr + tr + [0, 0, 0.1], 1.0, 0)
    run(S['pc'], 0.5, 0)
    pf = d.xpos[mug]
    tgt = m0 + tr
    tilt = float(np.degrees(np.arccos(np.clip(d.xmat[mug][8], -1, 1))))
    M.update(mug_dims=[W, D, H], strategy='rim_pinch', grasp_pinch_z=float(zg), left_pad_contact_lift=L, right_pad_contact_lift=R, both_pads_lift=L and R, pad_normal_force_N=float(F), both_pads_transport=Lt and Rt, lift_m=lift, lift_success=lift > 0.07, place_xy_error_m=float(np.linalg.norm(pf[:2] - tgt[:2])), place_z_m=float(pf[2] - m0[2]), final_tilt_deg=tilt, released=not any(cs()[:2]), place_success=bool(np.linalg.norm(pf[:2] - tgt[:2]) < 0.02 and tilt < 10 and (abs(pf[2] - m0[2]) < 0.01)))
    M['warnings'] = sum((w.number for w in d.warning))
    M['table_contact'] = any((tab in c.geom and bool(mg.intersection(c.geom)) for c in d.contact))
    M['success'] = bool(M['lift_success'] and L and R and Lt and Rt and M['released'] and M['place_success'] and M['table_contact'] and (not M['warnings']))
    print(json.dumps(M, indent=2))


if __name__ == "__main__":
    trial(*sys.argv[1:])
