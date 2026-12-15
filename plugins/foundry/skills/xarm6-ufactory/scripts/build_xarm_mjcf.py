#!/usr/bin/env python3
"""Build the xArm6 + UFACTORY xArm Gripper MJCF bundles (single and dual).

Reads the xArm6 chains and cell geometry from ``dualxarm_description`` and the
UFACTORY xArm Gripper (two-finger linkage) from Menagerie's ``ufactory_xarm7``
package (``hand.xml`` plus its seven STL meshes), then writes
``xarm6_single.xml``, ``xarm6_dual.xml`` and the referenced meshes into
``--out``.

Usage:
  python build_xarm_mjcf.py \\
    --source /path/to/dualxarm_description \\
    --gripper /path/to/mujoco_menagerie/ufactory_xarm7 \\
    --out /path/to/assets/xarm6_ufactory
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import shutil
import xml.etree.ElementTree as ET

# Ready poses solved by damped least-squares IK for the TCP site, top-down
# (TCP z down, y along world +y). Single arm: upright at origin, TCP (0.30, 0, 0.30).
# Dual: left TCP (0.18, +0.16, 0.86), right TCP (0.18, -0.16, 0.86).
READY_Q = {
    "single": [0.0, -0.63153, -0.83315, 0.0, 1.46468, -3.141598],
    "left": [0.428091, 0.832925, -1.346886, 1.487572, 1.617704, 2.082808],
    "right": [-0.427660, 0.766565, -1.313542, -1.488781, 1.620632, -2.115725],
}

# Menagerie ufactory_xarm7 arm actuator defaults mapped onto the six xArm6 joints
# by the official xarm_ros effort classes (163.2 / 81.6 / 30.6 N*m).
ARM_ACTUATORS = {
    1: (1500, 150, 50, 10),  # gainprm, bias damping, force limit, joint damping
    2: (1500, 150, 50, 10),
    3: (1000, 100, 30, 5),
    4: (1000, 100, 30, 5),
    5: (800, 80, 20, 2),
    6: (800, 80, 20, 2),
}
GRIPPER_OPEN_Q = [0.0] * 6  # all six gripper joints at the open stop

GRIPPER_MESHES = {
    "base_link.stl": "xgripper_base_link.stl",
    "left_outer_knuckle.stl": "xgripper_left_outer_knuckle.stl",
    "left_finger.stl": "xgripper_left_finger.stl",
    "left_inner_knuckle.stl": "xgripper_left_inner_knuckle.stl",
    "right_outer_knuckle.stl": "xgripper_right_outer_knuckle.stl",
    "right_finger.stl": "xgripper_right_finger.stl",
    "right_inner_knuckle.stl": "xgripper_right_inner_knuckle.stl",
}

GRIPPER_BASE_INERTIAL = (
    '<inertial pos="-0.00065489 -0.0018497 0.048028" quat="0.997403 -0.0717512 -0.0061836 0.000477479"'
    ' mass="0.54156" diaginertia="0.000471093 0.000332307 0.000254799"/>'
)


def _qmul(a, b):
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return (
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by + ay * bw + az * bx - ax * bz,
        aw * bz + az * bw + ax * by - ay * bx,
    )


def _rpy_to_quat(rpy):
    r, p, y = rpy
    qx = (math.cos(r / 2), math.sin(r / 2), 0.0, 0.0)
    qy = (math.cos(p / 2), 0.0, math.sin(p / 2), 0.0)
    qz = (math.cos(y / 2), 0.0, 0.0, math.sin(y / 2))
    return _qmul(_qmul(qz, qy), qx)


def _num(x):
    s = f"{float(x):.10g}"
    return "0" if s in ("-0", "-0.0") else s


def _vec(values):
    return " ".join(_num(v) for v in values)


def _pose_attrs(xyz, rpy):
    attrs = ""
    if any(abs(v) > 1e-12 for v in xyz):
        attrs += f' pos="{_vec(xyz)}"'
    if any(abs(v) > 1e-12 for v in rpy):
        attrs += f' quat="{_vec(_rpy_to_quat(rpy))}"'
    return attrs


def _origin(element):
    origin = element.find("origin") if element is not None else None
    if origin is None:
        return [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]
    xyz = [float(v) for v in origin.get("xyz", "0 0 0").split()]
    rpy = [float(v) for v in origin.get("rpy", "0 0 0").split()]
    return xyz, rpy


def parse_urdf(path: Path):
    root = ET.parse(path).getroot()
    links = {}
    for link in root.findall("link"):
        name = link.get("name")
        inertial = None
        ine = link.find("inertial")
        if ine is not None:
            ixyz, irpy = _origin(ine)
            mass = float(ine.find("mass").get("value"))
            inertia = {k: float(ine.find("inertia").get(k)) for k in ("ixx", "ixy", "ixz", "iyy", "iyz", "izz")}
            inertial = (ixyz, irpy, mass, inertia)
        visuals = []
        for vis in link.findall("visual"):
            oxyz, orpy = _origin(vis)
            mesh = vis.find("geometry/mesh").get("filename")
            material = vis.find("material")
            material = material.get("name") if material is not None else "white"
            visuals.append((oxyz, orpy, mesh, material))
        collisions = []
        for col in link.findall("collision"):
            oxyz, orpy = _origin(col)
            mesh = col.find("geometry/mesh").get("filename")
            collisions.append((oxyz, orpy, mesh))
        links[name] = {
            "inertial": inertial,
            "visuals": visuals,
            "collisions": collisions,
            "material": visuals[0][3] if visuals else "white",
        }
    joints = {}
    children = {}
    for joint in root.findall("joint"):
        name = joint.get("name")
        oxyz, orpy = _origin(joint)
        axis = joint.find("axis")
        limit = joint.find("limit")
        data = {
            "name": name,
            "type": joint.get("type"),
            "parent": joint.find("parent").get("link"),
            "child": joint.find("child").get("link"),
            "xyz": oxyz,
            "rpy": orpy,
            "axis": [float(v) for v in axis.get("xyz").split()] if axis is not None else [0.0, 0.0, 1.0],
            "range": [float(limit.get("lower")), float(limit.get("upper"))] if limit is not None else None,
        }
        joints[name] = data
        children.setdefault(data["parent"], []).append(data)
    return links, joints, children


def _mesh_name(urdf_file: str, kind: str) -> str:
    stem = Path(urdf_file).stem
    if kind == "visual":
        return "table" if stem == "base_link" else stem
    return "table_col" if stem == "base_link" else stem + "_col"


def _mesh_file(urdf_file: str, kind: str) -> str:
    return _mesh_name(urdf_file, kind) + Path(urdf_file).suffix.lower()


class _Builder:
    def __init__(self, links, children, source: Path):
        self.links = links
        self.children = children
        self.source = source
        self.meshes = {}  # asset name -> (source path, file name)
        self.body_count = 0

    def _register_mesh(self, name: str, path: Path, file_name: str):
        self.meshes[name] = (path, file_name)

    def _inertial(self, link_name: str) -> str:
        inertial = self.links[link_name]["inertial"]
        if inertial is None:
            return ""
        xyz, rpy, mass, inertia = inertial
        quat = _rpy_to_quat(rpy)
        attrs = ""
        if any(abs(v) > 1e-12 for v in xyz):
            attrs += f' pos="{_vec(xyz)}"'
        if any(abs(q - i) > 1e-12 for q, i in zip(quat, (1, 0, 0, 0))):
            attrs += f' quat="{_vec(quat)}"'
        full = " ".join(_num(inertia[k]) for k in ("ixx", "iyy", "izz", "ixy", "ixz", "iyz"))
        return f'<inertial{attrs} mass="{_num(mass)}" fullinertia="{full}"/>'

    def _geoms(self, link_name: str, indent: str) -> list[str]:
        link = self.links[link_name]
        out = []
        for xyz, rpy, urdf_file, material in link["visuals"]:
            name = _mesh_name(urdf_file, "visual")
            self._register_mesh(name, (self.source / "urdf" / urdf_file).resolve(), _mesh_file(urdf_file, "visual"))
            out.append(
                f'{indent}<geom type="mesh" contype="0" conaffinity="0" group="2" density="0"'
                f'{_pose_attrs(xyz, rpy)} material="{material}" mesh="{name}"/>'
            )
        for xyz, rpy, urdf_file in link["collisions"]:
            name = _mesh_name(urdf_file, "collision")
            self._register_mesh(name, (self.source / "urdf" / urdf_file).resolve(), _mesh_file(urdf_file, "collision"))
            out.append(
                f'{indent}<geom type="mesh" contype="1" conaffinity="1" group="3" density="0"'
                f'{_pose_attrs(xyz, rpy)} material="{link["material"]}" mesh="{name}"/>'
            )
        return out

    def _joint(self, name: str, joint_xml: dict, indent: str) -> str:
        lo, hi = joint_xml["range"]
        damping = ARM_ACTUATORS[int(name[-1])][3]
        return (
            f'{indent}<joint name="{name}" axis="{_vec(joint_xml["axis"])}"'
            f' range="{_num(lo)} {_num(hi)}" armature="0.1" frictionloss="1" damping="{_num(damping)}"/>'
        )

    def arm(self, link_name: str, body_name: str, joint_xml: dict | None, indent: str,
            strip_left: bool = False, gripper_prefix: str = "") -> list[str]:
        """Emit one arm chain. `body_name` is the output body name for `link_name`."""
        self.body_count += 1
        attrs = ""
        if joint_xml is not None:
            attrs = _pose_attrs(joint_xml["xyz"], joint_xml["rpy"])
        out = [f'{indent}<body name="{body_name}"{attrs}>']
        inner = indent + "  "
        inertial = self._inertial(link_name)
        if inertial:
            out.append(inner + inertial)
        if joint_xml is not None and joint_xml["type"] == "revolute":
            jname = joint_xml["name"]
            if strip_left and jname.startswith("left_"):
                jname = jname[len("left_"):]
            out.append(self._joint(jname, joint_xml, inner))
        out.extend(self._geoms(link_name, inner))
        for child in self.children.get(link_name, []):
            if child["child"].endswith("_link_eef"):
                continue
            cname = child["child"]
            if strip_left and cname.startswith("left_"):
                cname = cname[len("left_"):]
            out.extend(self.arm(child["child"], cname, child, inner, strip_left, gripper_prefix))
        if link_name.endswith("link6"):
            out.extend(gripper_xml(gripper_prefix, inner))
        out.append(f"{indent}</body>")
        return out


def gripper_xml(prefix: str, indent: str) -> list[str]:
    """UFACTORY xArm Gripper (Menagerie ufactory_xarm7/hand.xml layout)."""
    p = prefix
    i = indent
    j = indent + "  "
    k = indent + "    "
    l = indent + "      "
    m = indent + "        "
    return [
        f'{i}<body name="{p}xarm_gripper_base_link" pos="0 0 0" quat="0 0 0 1">',
        f'{j}{GRIPPER_BASE_INERTIAL}',
        f'{j}<geom type="mesh" contype="1" conaffinity="1" group="0" density="0" material="white" mesh="xgripper_base_link"/>',
        f'{j}<site name="{p}tcp" pos="0 0 0.172" size="0.004 0.004 0.004" rgba="1 0 0 1"/>',
        # left finger branch
        f'{j}<body name="{p}left_outer_knuckle" pos="0 0.035 0.059098">',
        f'{k}<inertial pos="0 0.021559 0.015181" quat="0.47789 0.87842 0 0" mass="0.033618" diaginertia="1.9111e-05 1.79089e-05 1.90167e-06"/>',
        f'{k}<joint name="{p}left_driver_joint" axis="1 0 0" range="0 0.85" armature="0.005" damping="0.1" frictionloss="1" solreflimit="0.005 1"/>',
        f'{k}<geom type="mesh" contype="1" conaffinity="1" group="0" density="0" material="black" mesh="xgripper_left_outer_knuckle"/>',
        f'{k}<body name="{p}left_finger" pos="0 0.035465 0.042039">',
        f'{l}<inertial pos="0 -0.016413 0.029258" quat="0.697634 0.115353 -0.115353 0.697634" mass="0.048304" diaginertia="1.88037e-05 1.7493e-05 3.56792e-06"/>',
        f'{l}<joint name="{p}left_finger_joint" axis="-1 0 0" range="0 0.85" armature="0.1" frictionloss="1" solreflimit="0.005 1"/>',
        f'{l}<geom type="mesh" contype="0" conaffinity="0" group="2" density="0" material="black" mesh="xgripper_left_finger"/>',
        f'{l}<geom name="{p}left_finger_pad_1" type="box" contype="1" conaffinity="1" group="3" friction="0.7 0.005 0.0001" solimp="0.95 0.99 0.001" solref="0.004 1" mass="0" priority="1" size="0.015 0.002 0.0095" rgba="0.0 0.1 0.7 1" pos="0 -0.024003 0.032"/>',
        f'{l}<geom name="{p}left_finger_pad_2" type="box" contype="1" conaffinity="1" group="3" friction="0.6 0.005 0.0001" solimp="0.95 0.99 0.001" solref="0.004 1" mass="0" priority="1" size="0.015 0.002 0.0095" rgba="0.0 0.5 0.5 1" pos="0 -0.024003 0.050"/>',
        f'{k}</body>',
        f'{k}</body>',
        f'{j}<body name="{p}left_inner_knuckle" pos="0 0.02 0.074098">',
        f'{k}<inertial pos="1.86601e-06 0.0220468 0.0261335" quat="0.664139 -0.242732 0.242713 0.664146" mass="0.0230126" diaginertia="8.34216e-06 6.0949e-06 2.75601e-06"/>',
        f'{k}<joint name="{p}left_inner_knuckle_joint" axis="1 0 0" range="0 0.85" armature="0.1" frictionloss="1" stiffness="0.05" springref="2.62" damping="0.00125"/>',
        f'{k}<geom type="mesh" contype="1" conaffinity="1" group="0" density="0" material="black" mesh="xgripper_left_inner_knuckle"/>',
        f'{k}</body>',
        # right finger branch
        f'{j}<body name="{p}right_outer_knuckle" pos="0 -0.035 0.059098">',
        f'{k}<inertial pos="0 -0.021559 0.015181" quat="0.87842 0.47789 0 0" mass="0.033618" diaginertia="1.9111e-05 1.79089e-05 1.90167e-06"/>',
        f'{k}<joint name="{p}right_driver_joint" axis="-1 0 0" range="0 0.85" armature="0.005" damping="0.1" frictionloss="1" solreflimit="0.005 1"/>',
        f'{k}<geom type="mesh" contype="1" conaffinity="1" group="0" density="0" material="black" mesh="xgripper_right_outer_knuckle"/>',
        f'{k}<body name="{p}right_finger" pos="0 -0.035465 0.042039">',
        f'{l}<inertial pos="0 0.016413 0.029258" quat="0.697634 -0.115356 0.115356 0.697634" mass="0.048304" diaginertia="1.88038e-05 1.7493e-05 3.56779e-06"/>',
        f'{l}<joint name="{p}right_finger_joint" axis="1 0 0" range="0 0.85" armature="0.1" frictionloss="1" solreflimit="0.005 1"/>',
        f'{l}<geom type="mesh" contype="0" conaffinity="0" group="2" density="0" material="black" mesh="xgripper_right_finger"/>',
        f'{l}<geom name="{p}right_finger_pad_1" type="box" contype="1" conaffinity="1" group="3" friction="0.7 0.005 0.0001" solimp="0.95 0.99 0.001" solref="0.004 1" mass="0" priority="1" size="0.015 0.002 0.0095" rgba="0.0 0.1 0.7 1" pos="0 0.024003 0.032"/>',
        f'{l}<geom name="{p}right_finger_pad_2" type="box" contype="1" conaffinity="1" group="3" friction="0.6 0.005 0.0001" solimp="0.95 0.99 0.001" solref="0.004 1" mass="0" priority="1" size="0.015 0.002 0.0095" rgba="0.0 0.5 0.5 1" pos="0 0.024003 0.050"/>',
        f'{k}</body>',
        f'{k}</body>',
        f'{j}<body name="{p}right_inner_knuckle" pos="0 -0.02 0.074098">',
        f'{k}<inertial pos="1.866e-06 -0.022047 0.026133" quat="0.66415 0.242702 -0.242721 0.664144" mass="0.023013" diaginertia="8.34209e-06 6.0949e-06 2.75601e-06"/>',
        f'{k}<joint name="{p}right_inner_knuckle_joint" axis="-1 0 0" range="0 0.85" armature="0.1" frictionloss="1" stiffness="0.05" springref="2.62" damping="0.00125"/>',
        f'{k}<geom type="mesh" contype="1" conaffinity="1" group="0" density="0" material="black" mesh="xgripper_right_inner_knuckle"/>',
        f'{k}</body>',
        f'{i}</body>',
    ]


def _gripper_sections(prefixes: list[str]) -> tuple[list[str], list[str], list[str]]:
    contact, tendon, equality = [], [], []
    for p in prefixes:
        contact.extend(
            [
                f'    <exclude body1="{p}right_inner_knuckle" body2="{p}right_outer_knuckle"/>',
                f'    <exclude body1="{p}right_inner_knuckle" body2="{p}right_finger"/>',
                f'    <exclude body1="{p}left_inner_knuckle" body2="{p}left_outer_knuckle"/>',
                f'    <exclude body1="{p}left_inner_knuckle" body2="{p}left_finger"/>',
                f'    <exclude body1="{p}left_inner_knuckle" body2="{p}xarm_gripper_base_link"/>',
                f'    <exclude body1="{p}right_inner_knuckle" body2="{p}xarm_gripper_base_link"/>',
                f'    <exclude body1="{p}left_outer_knuckle" body2="{p}xarm_gripper_base_link"/>',
                f'    <exclude body1="{p}right_outer_knuckle" body2="{p}xarm_gripper_base_link"/>',
            ]
        )
        tendon.extend(
            [
                f'    <fixed name="{p}split">',
                f'      <joint joint="{p}right_driver_joint" coef="0.5"/>',
                f'      <joint joint="{p}left_driver_joint" coef="0.5"/>',
                f'    </fixed>',
            ]
        )
        equality.extend(
            [
                f'    <connect anchor="0 0.015 0.015" body1="{p}right_finger" body2="{p}right_inner_knuckle" solref="0.005 1"/>',
                f'    <connect anchor="0 -0.015 0.015" body1="{p}left_finger" body2="{p}left_inner_knuckle" solref="0.005 1"/>',
                f'    <joint joint1="{p}left_driver_joint" joint2="{p}right_driver_joint" polycoef="0 1 0 0 0" solref="0.005 1"/>',
            ]
        )
    return contact, tendon, equality


def _actuators(arms) -> list[str]:
    """arms: list of (prefix, base_joint_limits)."""
    out = []
    for p, limits in arms:
        for i in range(1, 7):
            gain, bias_damp, force, _ = ARM_ACTUATORS[i]
            lo, hi = limits[i - 1]
            out.append(
                f'    <general name="{p}joint{i}" joint="{p}joint{i}" ctrllimited="true"'
                f' ctrlrange="{_num(lo)} {_num(hi)}" biastype="affine" gainprm="{gain}"'
                f' biasprm="0 -{gain} -{bias_damp}" forcerange="-{force} {force}"/>'
            )
        out.append(
            f'    <general name="{p}gripper" tendon="{p}split" ctrllimited="true" ctrlrange="0 255"'
            f' forcerange="-50 50" biastype="affine" gainprm="0.333" biasprm="0 -100 -10"/>'
        )
    return out


def _assemble(model_name: str, world_lines: list[str], builder: _Builder, gripper_prefixes: list[str],
              arms: list[tuple[str, list[list[float]]]], keyframe_qpos: list[float]) -> str:
    contact, tendon, equality = _gripper_sections(gripper_prefixes)
    out = [
        "<!-- Derived from FYP dualxarm_description (xArm6) and MuJoCo Menagerie",
        "     ufactory_xarm7/hand.xml (UFACTORY xArm Gripper). BSD-3-Clause;",
        "     see NOTICE.md. Source assets are unchanged. -->",
        f'<mujoco model="{model_name}">',
        '  <compiler angle="radian" autolimits="true" meshdir="meshes/"/>',
        "",
        '  <option integrator="implicitfast" cone="elliptic" impratio="10"/>',
        "",
        "  <visual>",
        '    <global offwidth="640" offheight="480"/>',
        '    <map znear="0.03"/>',
        "  </visual>",
        "",
        '  <statistic extent="1"/>',
        "",
        "  <asset>",
        '    <material name="white" rgba="0.92 0.92 0.92 1"/>',
        '    <material name="aluminium" rgba="0.70 0.72 0.75 1"/>',
        '    <material name="table" rgba="0.45 0.45 0.48 1"/>',
        '    <material name="black" rgba="0.149 0.149 0.149 1"/>',
    ]
    for name in sorted(builder.meshes):
        out.append(f'    <mesh name="{name}" file="{builder.meshes[name][1]}"/>')
    for file_name in sorted(GRIPPER_MESHES.values()):
        out.append(f'    <mesh name="{Path(file_name).stem}" file="{file_name}"/>')
    out += ["  </asset>", "", "  <worldbody>"]
    out.extend(world_lines)
    out += ["  </worldbody>", ""]
    out += ["  <contact>", *contact, "  </contact>", ""]
    out += ["  <tendon>", *tendon, "  </tendon>", ""]
    out += ["  <equality>", *equality, "  </equality>", ""]
    out += ["  <actuator>", *_actuators(arms), "  </actuator>", ""]
    out += [
        "  <keyframe>",
        f'    <key name="ready" qpos="{_vec(keyframe_qpos)}"/>',
        "  </keyframe>",
        "</mujoco>",
        "",
    ]
    return "\n".join(out)


def build_single(links, joints, children, builder: _Builder) -> str:
    ready = READY_Q["single"]
    world = builder.arm("left_link_base", "link_base", None, "    ", strip_left=True)
    gripper_prefixes = [""]
    limits = [joints[f"left_joint{i}"]["range"] for i in range(1, 7)]
    qpos = ready + GRIPPER_OPEN_Q
    return _assemble("foundry_xarm6_single", world, builder, gripper_prefixes, [("", limits)], qpos)


def build_dual(links, joints, children, builder: _Builder) -> str:
    lines = []
    # Table (root) and stand from the dualxarm_description URDF.
    lines.append('    <body name="base_link">')
    lines.extend(builder._geoms("base_link", "      "))
    lines.append('      <body name="stand_link" pos="-0.3375 0.0125 0.706">')
    lines.append("        " + builder._inertial("stand_link"))
    lines.extend(builder._geoms("stand_link", "        "))
    for arm in ("left", "right"):
        mount = joints[f"{arm}_mount_joint"]
        lines.extend(
            builder.arm(
                f"{arm}_link_base",
                f"{arm}_link_base",
                mount,
                "        ",
                strip_left=False,
                gripper_prefix=arm + "_",
            )
        )
    lines.append("      </body>")
    lines.append("    </body>")
    gripper_prefixes = ["left_", "right_"]
    arms = [
        ("left_", [joints[f"left_joint{i}"]["range"] for i in range(1, 7)]),
        ("right_", [joints[f"right_joint{i}"]["range"] for i in range(1, 7)]),
    ]
    qpos = READY_Q["left"] + GRIPPER_OPEN_Q + READY_Q["right"] + GRIPPER_OPEN_Q
    return _assemble("foundry_xarm6_dual", lines, builder, gripper_prefixes, arms, qpos)


def copy_meshes(builder: _Builder, gripper_dir: Path, out_dir: Path):
    mesh_dir = out_dir / "meshes"
    mesh_dir.mkdir(parents=True, exist_ok=True)
    for asset_name, (source, file_name) in builder.meshes.items():
        dest = mesh_dir / file_name
        if not source.is_file():
            raise FileNotFoundError(f"Missing source mesh {source}")
        shutil.copyfile(source, dest)
    for src_name, dest_name in GRIPPER_MESHES.items():
        src = gripper_dir / "assets" / src_name
        if not src.is_file():
            raise FileNotFoundError(f"Missing gripper mesh {src}")
        shutil.copyfile(src, mesh_dir / dest_name)
    shutil.copyfile(gripper_dir / "LICENSE", out_dir / "LICENSE")
    package_xml = builder.source / "package.xml"
    if package_xml.is_file():
        shutil.copyfile(package_xml, out_dir / "SOURCE_package.xml")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="dualxarm_description directory")
    parser.add_argument("--gripper", type=Path, required=True, help="Menagerie ufactory_xarm7 directory")
    parser.add_argument("--out", type=Path, required=True, help="output asset directory")
    args = parser.parse_args()

    urdf = args.source / "urdf" / "dualxarm_relative_paths.urdf"
    links, joints, children = parse_urdf(urdf)
    args.out.mkdir(parents=True, exist_ok=True)

    single_builder = _Builder(links, children, args.source)
    single_xml = build_single(links, joints, children, single_builder)
    dual_builder = _Builder(links, children, args.source)
    dual_xml = build_dual(links, joints, children, dual_builder)
    missing = set(single_builder.meshes) - set(dual_builder.meshes)
    if missing:
        raise RuntimeError(f"Single variant uses meshes not in dual variant: {sorted(missing)}")
    copy_meshes(dual_builder, args.gripper, args.out)
    (args.out / "xarm6_single.xml").write_text(single_xml)
    (args.out / "xarm6_dual.xml").write_text(dual_xml)
    print(f"Wrote {args.out / 'xarm6_single.xml'} and {args.out / 'xarm6_dual.xml'}"
          f" with {len(dual_builder.meshes) + len(GRIPPER_MESHES)} meshes")


if __name__ == "__main__":
    main()
