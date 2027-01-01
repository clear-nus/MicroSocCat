#!/usr/bin/env python3
"""Build the Gazebo SoCCat model from the MuJoCo MJCF.

Reads (does not modify) the v1.5 MJCF and robot.yaml in the soccat_rl submodule
and writes perception/models/soccat/model.sdf. Visual meshes stay in the
submodule; this script only records their names. Joints are locked at the
STAND pose. A physics diff-drive base (hidden wheels and casters) moves the
standing robot, so the Gazebo IMU sees real acceleration. Walking is not ported.

Also writes sensor_frames.yaml, which write_openvins_calib.py and
evaluate_vio.py read for the camera and IMU positions.
"""

from __future__ import annotations

import math
import os
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MJCF = ROOT / "soccat_rl/src/mjlab_microduck/robot/soccat_v15/robot_soccat.xml"
ROBOT_YAML = ROOT / "robot.yaml"
OUT_DIR = ROOT / "perception/models/soccat"
MESH_DIR = ROOT / "soccat_rl/src/mjlab_microduck/robot/soccat_v15/assets"

# Playground eye camera (soccat_rl/playground/sim.py): fovy 70 deg, 20 deg down,
# offset from the head_pitch body at STAND.
EYE_FWD = 0.055
EYE_UP = 0.01
CAM_FOVY_DEG = 70.0
CAM_TILT_DEG = 20.0
CAM_WIDTH = 640
CAM_HEIGHT = 480
CAM_RATE = 20.0

# Trunk IMU site from robot.yaml / MJCF, metres, trunk frame.
IMU_POS = (0.01498, 0.0, 0.03744)
IMU_RATE = 200.0

STAND_Z = 0.1189  # robot.yaml stand_height_mm

# BMI088-class densities, converted to Gazebo per-sample stddev at IMU_RATE.
# density * sqrt(rate). Bias random walk is left to OpenVINS; Gazebo IMU
# noise here is white noise only.
GYRO_NOISE_DENSITY = 1.5e-4  # rad/s/sqrt(Hz)
ACCEL_NOISE_DENSITY = 2.0e-3  # m/s^2/sqrt(Hz)


def parse_stand(yaml_text: str) -> list[float]:
    for line in yaml_text.splitlines():
        if line.startswith("  stand:"):
            raw = line.split(":", 1)[1].strip()
            return [float(x) for x in raw.strip("[]").split(",")]
    raise RuntimeError("stand pose not found in robot.yaml")


def joint_order_from_mjcf(world: ET.Element) -> list[str]:
    names = []
    for joint in world.iter("joint"):
        name = joint.get("name")
        if name and not name.startswith("passive_"):
            names.append(name)
    return names


def rpy_from_axis_angle(axis: tuple[float, float, float], angle: float) -> tuple[float, float, float]:
    """SDF pose is roll-pitch-yaw. Convert axis-angle to RPY (XYZ fixed)."""
    ax, ay, az = axis
    n = math.sqrt(ax * ax + ay * ay + az * az) or 1.0
    ax, ay, az = ax / n, ay / n, az / n
    c, s = math.cos(angle), math.sin(angle)
    t = 1.0 - c
    # rotation matrix, column vectors
    r00 = t * ax * ax + c
    r01 = t * ax * ay - s * az
    r02 = t * ax * az + s * ay
    r10 = t * ax * ay + s * az
    r11 = t * ay * ay + c
    r12 = t * ay * az - s * ax
    r20 = t * ax * az - s * ay
    r21 = t * ay * az + s * ax
    r22 = t * az * az + c
    # XYZ extrinsic = RPY: R = Rz(yaw) Ry(pitch) Rx(roll)
    pitch = math.asin(max(-1.0, min(1.0, -r20)))
    if abs(math.cos(pitch)) > 1e-8:
        roll = math.atan2(r21, r22)
        yaw = math.atan2(r10, r00)
    else:
        roll = math.atan2(-r12, r11)
        yaw = 0.0
    return roll, pitch, yaw


def fmt(vals) -> str:
    return " ".join(f"{v:.8g}" for v in vals)


def geom_skip(geom: ET.Element) -> bool:
    name = geom.get("name") or ""
    cls = geom.get("class") or ""
    if name.endswith("_collision") or cls in {"collision", "foot_collision"}:
        return True
    if cls == "extra":
        return True
    if geom.get("type") == "mesh" or geom.get("mesh"):
        return False
    # tail capsules and plug boxes are visual
    if geom.get("type") in {"capsule", "box", "sphere"}:
        return False
    return True


def mesh_uri(mesh_name: str) -> str:
    # Resolved at runtime by perception/scripts/link_meshes.py, which points
    # models/soccat/meshes at the submodule assets. Relative URIs keep the
    # committed SDF portable across machines.
    return f"meshes/{mesh_name}.stl"


def visual_xml(geom: ET.Element, indent: str) -> str:
    name = geom.get("name") or "geom"
    pos = [float(x) for x in (geom.get("pos") or "0 0 0").split()]
    rgba = geom.get("rgba") or "0.95 0.9 0.8 1"
    gtype = geom.get("type") or ("mesh" if geom.get("mesh") else "sphere")
    lines = [
        f'{indent}<visual name="{name}">',
        f"{indent}  <pose>{fmt(pos)} 0 0 0</pose>",
        f"{indent}  <geometry>",
    ]
    if gtype == "mesh" or geom.get("mesh"):
        mesh = geom.get("mesh")
        lines += [
            f"{indent}    <mesh>",
            f"{indent}      <uri>{mesh_uri(mesh)}</uri>",
            f"{indent}      <scale>0.001 0.001 0.001</scale>",
            f"{indent}    </mesh>",
        ]
    elif gtype == "capsule":
        size = float((geom.get("size") or "0.0024").split()[0])
        fromto = [float(x) for x in geom.get("fromto").split()]
        dx, dy, dz = fromto[3] - fromto[0], fromto[4] - fromto[1], fromto[5] - fromto[2]
        length = math.sqrt(dx * dx + dy * dy + dz * dz)
        cx = 0.5 * (fromto[0] + fromto[3])
        cy = 0.5 * (fromto[1] + fromto[4])
        cz = 0.5 * (fromto[2] + fromto[5])
        # capsule along +Z; rotate Z onto the segment
        if length < 1e-9:
            yaw = pitch = 0.0
        else:
            yaw = math.atan2(dy, dx)
            pitch = math.atan2(math.sqrt(dx * dx + dy * dy), dz)
        # rewrite pose for capsule centre
        lines[1] = f"{indent}  <pose>{fmt((cx, cy, cz, 0.0, pitch, yaw))}</pose>"
        lines += [
            f"{indent}    <capsule>",
            f"{indent}      <radius>{size:.8g}</radius>",
            f"{indent}      <length>{length:.8g}</length>",
            f"{indent}    </capsule>",
        ]
    elif gtype == "box":
        size = [float(x) for x in geom.get("size").split()]
        lines += [
            f"{indent}    <box><size>{fmt([2 * s for s in size])}</size></box>",
        ]
    else:
        size = float((geom.get("size") or "0.004").split()[0])
        lines += [f"{indent}    <sphere><radius>{size:.8g}</radius></sphere>"]
    lines += [
        f"{indent}  </geometry>",
        f"{indent}  <material>",
        f"{indent}    <ambient>{rgba}</ambient>",
        f"{indent}    <diffuse>{rgba}</diffuse>",
        f"{indent}  </material>",
        f"{indent}</visual>",
    ]
    return "\n".join(lines)


def inertial_xml(mass: float, indent: str) -> str:
    mass = max(mass, 1e-4)
    # compact box inertia, enough for the locked-joint standing model
    i = mass * 0.01
    return "\n".join(
        [
            f"{indent}<inertial>",
            f"{indent}  <mass>{mass:.8g}</mass>",
            f"{indent}  <inertia>",
            f"{indent}    <ixx>{i:.8g}</ixx><iyy>{i:.8g}</iyy><izz>{i:.8g}</izz>",
            f"{indent}    <ixy>0</ixy><ixz>0</ixz><iyz>0</iyz>",
            f"{indent}  </inertia>",
            f"{indent}</inertial>",
        ]
    )


def body_mass(body: ET.Element) -> float:
    mass = 0.0
    for geom in body.findall("geom"):
        if geom_skip(geom) and (geom.get("class") != "extra"):
            continue
        if geom.get("mass"):
            mass += float(geom.get("mass"))
    return mass


def emit_body(
    body: ET.Element,
    stand: dict[str, float],
    parent: str | None,
    chunks: list[str],
) -> None:
    name = body.get("name")
    # Trunk spawn height is the STAND keyframe on the model pose, not the MJCF zero-pose z.
    if name == "trunk_base":
        pos = [0.0, 0.0, 0.0]
    else:
        pos = [float(x) for x in (body.get("pos") or "0 0 0").split()]
    joints = [j for j in body.findall("joint") if not (j.get("name") or "").startswith("passive_")]
    # passive tail joints: lock at zero
    rpy = (0.0, 0.0, 0.0)
    if joints:
        axis = tuple(float(x) for x in joints[0].get("axis").split())
        angle = stand.get(joints[0].get("name"), 0.0)
        rpy = rpy_from_axis_angle(axis, angle)
    pose = pos + list(rpy)

    visuals = []
    for geom in body.findall("geom"):
        if geom_skip(geom):
            continue
        visuals.append(visual_xml(geom, "      "))

    mass = body_mass(body)
    link = [
        f'    <link name="{name}">',
        "      <gravity>true</gravity>",
        # MJCF body positions are relative to the parent body; an SDF link pose without relative_to is relative
        # to the model frame, which would collapse every limb (and the head camera) towards the trunk origin.
        f'      <pose relative_to="{parent}">{fmt(pose)}</pose>' if parent else f"      <pose>{fmt(pose)}</pose>",
        inertial_xml(mass if mass > 0 else 0.01, "      "),
        *visuals,
    ]

    if name == "trunk_base":
        # simple collision so the standing model rests on the floor if physics is on
        link += [
            # Wheels and casters carry the standing model. Mesh collision is
            # omitted so the visual pose stays stable.
            '      <sensor name="trunk_imu" type="imu">',
            f"        <pose>{fmt(IMU_POS)} 0 0 0</pose>",
            "        <always_on>true</always_on>",
            f"        <update_rate>{IMU_RATE:.1f}</update_rate>",
            "        <topic>/soccat/imu</topic>",
            "        <imu>",
            "          <angular_velocity>",
            *[
                f"            <{ax}><noise type=\"gaussian\"><mean>0</mean><stddev>{GYRO_NOISE_DENSITY * math.sqrt(IMU_RATE):.8g}</stddev><bias_mean>0</bias_mean><bias_stddev>0.0008</bias_stddev></noise></{ax}>"
                for ax in ("x", "y", "z")
            ],
            "          </angular_velocity>",
            "          <linear_acceleration>",
            *[
                f"            <{ax}><noise type=\"gaussian\"><mean>0</mean><stddev>{ACCEL_NOISE_DENSITY * math.sqrt(IMU_RATE):.8g}</stddev><bias_mean>0</bias_mean><bias_stddev>0.02</bias_stddev></noise></{ax}>"
                for ax in ("x", "y", "z")
            ],
            "          </linear_acceleration>",
            "        </imu>",
            "      </sensor>",
        ]

    if name == "head_pitch":
        # Gazebo camera looks along +X. Playground look is 20 deg down from +X.
        tilt = math.radians(CAM_TILT_DEG)
        fy = CAM_HEIGHT / (2.0 * math.tan(math.radians(CAM_FOVY_DEG) / 2.0))
        fx = fy
        cx = CAM_WIDTH / 2.0
        cy = CAM_HEIGHT / 2.0
        link += [
            '      <sensor name="head_camera" type="camera">',
            f"        <pose>{EYE_FWD} 0 {EYE_UP} 0 {tilt:.8g} 0</pose>",
            "        <always_on>true</always_on>",
            f"        <update_rate>{CAM_RATE:.1f}</update_rate>",
            "        <topic>/soccat/camera</topic>",
            "        <camera>",
            "          <horizontal_fov>"
            + f"{2.0 * math.atan(math.tan(math.radians(CAM_FOVY_DEG) / 2.0) * CAM_WIDTH / CAM_HEIGHT):.8g}"
            + "</horizontal_fov>",
            f"          <image><width>{CAM_WIDTH}</width><height>{CAM_HEIGHT}</height><format>R8G8B8</format></image>",
            "          <clip><near>0.02</near><far>20</far></clip>",
            "          <noise><type>gaussian</type><mean>0</mean><stddev>0.004</stddev></noise>",
            "        </camera>",
            "      </sensor>",
            # small lens so the camera mount is visible on the head
            '      <visual name="head_camera_lens">',
            f"        <pose>{EYE_FWD} 0 {EYE_UP} 0 {tilt:.8g} 0</pose>",
            "        <geometry><cylinder><radius>0.006</radius><length>0.008</length></cylinder></geometry>",
            "        <material><ambient>0.05 0.05 0.08 1</ambient><diffuse>0.05 0.05 0.08 1</diffuse></material>",
            "      </visual>",
        ]

    link.append("    </link>")
    chunks.append("\n".join(link))

    if parent is not None:
        # SDF requires link and joint names to be unique. MJCF reuses the joint
        # name for the child body, so suffix the Gazebo joint.
        jname = (joints[0].get("name") + "_joint") if joints else f"{name}_fixed"
        chunks.append(
            "\n".join(
                [
                    f'    <joint name="{jname}" type="fixed">',
                    f"      <parent>{parent}</parent>",
                    f"      <child>{name}</child>",
                    "    </joint>",
                ]
            )
        )

    for child in body.findall("body"):
        emit_body(child, stand, name, chunks)


def head_origin_in_trunk(trunk: ET.Element, stand: dict[str, float]) -> list[float]:
    """head_pitch body origin in the trunk frame.

    Only valid while the neck and head joints are zero at STAND, which is also
    what the camera tilt in the calibration assumes. Fail if that changes.
    """

    def find(body: ET.Element) -> list[ET.Element] | None:
        for child in body.findall("body"):
            if child.get("name") == "head_pitch":
                return [child]
            below = find(child)
            if below:
                return [child, *below]
        return None

    chain = find(trunk)
    if chain is None:
        raise SystemExit("head_pitch body not found in the MJCF")
    origin = [0.0, 0.0, 0.0]
    for body in chain:
        for joint in body.findall("joint"):
            if abs(stand.get(joint.get("name"), 0.0)) > 1e-9:
                raise SystemExit(f"{joint.get('name')} is not zero at STAND; head frame needs rotation")
        if body.get("quat") or body.get("euler"):
            raise SystemExit(f"{body.get('name')} is rotated in the MJCF; head frame needs rotation")
        pos = [float(x) for x in (body.get("pos") or "0 0 0").split()]
        origin = [a + b for a, b in zip(origin, pos)]
    return origin


def drive_base_xml() -> str:
    """Hidden wheelbase under the standing mesh.

    VelocityControl moves the model without a physics acceleration, and the
    Gazebo IMU then reports gravity only. Diff-drive wheels keep the IMU
    consistent with the simulated motion. bob_joint and pitch_bob_joint add a
    small walking-like oscillation.
    """
    # Floor collision top is z=0.02. Wheel bottoms sit on that plane.
    wheel_r = 0.022
    floor_top = 0.02
    wz = floor_top + wheel_r - STAND_Z
    caster_r = 0.012
    cz = floor_top + caster_r - STAND_Z
    return f"""
    <link name="drive_base">
      <gravity>true</gravity>
      <inertial>
        <mass>0.05</mass>
        <inertia><ixx>0.0002</ixx><iyy>0.0002</iyy><izz>0.0002</izz><ixy>0</ixy><ixz>0</ixz><iyz>0</iyz></inertia>
      </inertial>
    </link>
    <link name="left_wheel">
      <pose>0.0 0.055 {wz:.8g} -1.5708 0 0</pose>
      <gravity>true</gravity>
      <inertial>
        <mass>0.02</mass>
        <inertia><ixx>2e-6</ixx><iyy>2e-6</iyy><izz>2e-6</izz><ixy>0</ixy><ixz>0</ixz><iyz>0</iyz></inertia>
      </inertial>
      <collision name="c">
        <geometry><cylinder><radius>{wheel_r}</radius><length>0.012</length></cylinder></geometry>
        <surface><friction><ode><mu>1.2</mu><mu2>1.2</mu2></ode></friction></surface>
      </collision>
    </link>
    <link name="right_wheel">
      <pose>0.0 -0.055 {wz:.8g} -1.5708 0 0</pose>
      <gravity>true</gravity>
      <inertial>
        <mass>0.02</mass>
        <inertia><ixx>2e-6</ixx><iyy>2e-6</iyy><izz>2e-6</izz><ixy>0</ixy><ixz>0</ixz><iyz>0</iyz></inertia>
      </inertial>
      <collision name="c">
        <geometry><cylinder><radius>{wheel_r}</radius><length>0.012</length></cylinder></geometry>
        <surface><friction><ode><mu>1.2</mu><mu2>1.2</mu2></ode></friction></surface>
      </collision>
    </link>
    <link name="front_caster">
      <pose>0.045 0 {cz:.8g} 0 0 0</pose>
      <gravity>true</gravity>
      <inertial>
        <mass>0.01</mass>
        <inertia><ixx>1e-6</ixx><iyy>1e-6</iyy><izz>1e-6</izz><ixy>0</ixy><ixz>0</ixz><iyz>0</iyz></inertia>
      </inertial>
      <collision name="c">
        <geometry><sphere><radius>{caster_r}</radius></sphere></geometry>
        <surface><friction><ode><mu>0.05</mu><mu2>0.05</mu2></ode></friction></surface>
      </collision>
    </link>
    <link name="rear_caster">
      <pose>-0.045 0 {cz:.8g} 0 0 0</pose>
      <gravity>true</gravity>
      <inertial>
        <mass>0.01</mass>
        <inertia><ixx>1e-6</ixx><iyy>1e-6</iyy><izz>1e-6</izz><ixy>0</ixy><ixz>0</ixz><iyz>0</iyz></inertia>
      </inertial>
      <collision name="c">
        <geometry><sphere><radius>{caster_r}</radius></sphere></geometry>
        <surface><friction><ode><mu>0.05</mu><mu2>0.05</mu2></ode></friction></surface>
      </collision>
    </link>
    <link name="pitch_carrier">
      <gravity>true</gravity>
      <inertial>
        <mass>0.01</mass>
        <inertia><ixx>1e-5</ixx><iyy>1e-5</iyy><izz>1e-5</izz><ixy>0</ixy><ixz>0</ixz><iyz>0</iyz></inertia>
      </inertial>
    </link>
    <joint name="left_wheel_joint" type="revolute">
      <parent>drive_base</parent>
      <child>left_wheel</child>
      <axis><xyz>0 0 1</xyz></axis>
    </joint>
    <joint name="right_wheel_joint" type="revolute">
      <parent>drive_base</parent>
      <child>right_wheel</child>
      <axis><xyz>0 0 1</xyz></axis>
    </joint>
    <joint name="front_caster_joint" type="fixed">
      <parent>drive_base</parent>
      <child>front_caster</child>
    </joint>
    <joint name="rear_caster_joint" type="fixed">
      <parent>drive_base</parent>
      <child>rear_caster</child>
    </joint>
    <joint name="pitch_bob_joint" type="revolute">
      <parent>drive_base</parent>
      <child>pitch_carrier</child>
      <axis>
        <xyz>0 1 0</xyz>
        <limit><lower>-0.08</lower><upper>0.08</upper></limit>
        <dynamics><damping>0.05</damping></dynamics>
      </axis>
    </joint>
    <joint name="bob_joint" type="prismatic">
      <parent>pitch_carrier</parent>
      <child>trunk_base</child>
      <axis>
        <xyz>0 0 1</xyz>
        <limit><lower>-0.012</lower><upper>0.012</upper></limit>
        <dynamics><damping>0.2</damping></dynamics>
      </axis>
    </joint>
"""


def main() -> None:
    if not MJCF.is_file():
        raise SystemExit(f"MJCF not found: {MJCF}. Clone MicroSocCat with submodules.")
    tree = ET.parse(MJCF)
    root = tree.getroot()
    world = root.find("worldbody")
    trunk = world.find("body")
    stand_vals = parse_stand(ROBOT_YAML.read_text())
    order = joint_order_from_mjcf(world)
    if len(order) != len(stand_vals):
        raise SystemExit(f"joint count {len(order)} != stand pose {len(stand_vals)}")
    stand = dict(zip(order, stand_vals))

    chunks: list[str] = []
    emit_body(trunk, stand, None, chunks)
    chunks.append(drive_base_xml())

    gyro_std = GYRO_NOISE_DENSITY * math.sqrt(IMU_RATE)
    accel_std = ACCEL_NOISE_DENSITY * math.sqrt(IMU_RATE)
    sdf = f"""<?xml version="1.0"?>
<!-- Generated by perception/scripts/generate_soccat_sdf.py from the v1.5 MJCF.
     Standing pose, locked joints, physics diff-drive base. Do not edit by hand. -->
<sdf version="1.9">
  <model name="soccat">
    <pose>0 0 {STAND_Z} 0 0 0</pose>
    <static>false</static>
    <self_collide>false</self_collide>
{chr(10).join(chunks)}
    <plugin filename="gz-sim-diff-drive-system" name="gz::sim::systems::DiffDrive">
      <left_joint>left_wheel_joint</left_joint>
      <right_joint>right_wheel_joint</right_joint>
      <wheel_separation>0.11</wheel_separation>
      <wheel_radius>0.022</wheel_radius>
      <topic>/model/soccat/cmd_vel</topic>
      <max_linear_acceleration>0.45</max_linear_acceleration>
      <min_linear_acceleration>-0.55</min_linear_acceleration>
      <max_angular_acceleration>1.2</max_angular_acceleration>
      <min_angular_acceleration>-1.2</min_angular_acceleration>
      <max_linear_velocity>0.30</max_linear_velocity>
      <min_linear_velocity>-0.15</min_linear_velocity>
      <odom_publish_frequency>0</odom_publish_frequency>
      <odom_topic>/model/soccat/diff_odom</odom_topic>
      <tf_topic>/model/soccat/diff_tf</tf_topic>
    </plugin>
    <plugin filename="gz-sim-joint-position-controller-system" name="gz::sim::systems::JointPositionController">
      <joint_name>bob_joint</joint_name>
      <topic>/model/soccat/bob_cmd</topic>
      <p_gain>8</p_gain>
      <i_gain>0</i_gain>
      <d_gain>1.5</d_gain>
      <cmd_max>4</cmd_max>
      <cmd_min>-4</cmd_min>
    </plugin>
    <plugin filename="gz-sim-joint-position-controller-system" name="gz::sim::systems::JointPositionController">
      <joint_name>pitch_bob_joint</joint_name>
      <topic>/model/soccat/pitch_cmd</topic>
      <p_gain>1.5</p_gain>
      <i_gain>0</i_gain>
      <d_gain>0.3</d_gain>
      <cmd_max>0.4</cmd_max>
      <cmd_min>-0.4</cmd_min>
    </plugin>
    <plugin filename="gz-sim-odometry-publisher-system" name="gz::sim::systems::OdometryPublisher">
      <odom_frame>world</odom_frame>
      <robot_base_frame>trunk_base</robot_base_frame>
      <odom_publish_frequency>50</odom_publish_frequency>
      <dimensions>3</dimensions>
    </plugin>
    <plugin filename="gz-sim-pose-publisher-system" name="gz::sim::systems::PosePublisher">
      <publish_link_pose>true</publish_link_pose>
      <publish_model_pose>true</publish_model_pose>
      <publish_sensor_pose>true</publish_sensor_pose>
      <use_pose_vector_msg>true</use_pose_vector_msg>
      <update_frequency>50</update_frequency>
    </plugin>
  </model>
</sdf>
"""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "model.sdf").write_text(sdf)
    (OUT_DIR / "model.config").write_text(
        """<?xml version="1.0"?>
<model>
  <name>soccat</name>
  <version>1.5</version>
  <sdf version="1.9">model.sdf</sdf>
  <description>SoCCat v1.5 standing model for Gazebo VIO. Derived from the MuJoCo MJCF.</description>
</model>
"""
    )
    meta = OUT_DIR / "sensor_frames.yaml"
    head = head_origin_in_trunk(trunk, stand)
    tilt = math.radians(CAM_TILT_DEG)
    fy = CAM_HEIGHT / (2.0 * math.tan(math.radians(CAM_FOVY_DEG) / 2.0))
    meta.write_text(
        f"""# Generated with the SDF. Camera and IMU frames at the STAND pose.
imu_rate_hz: {IMU_RATE}
camera_rate_hz: {CAM_RATE}
camera_width: {CAM_WIDTH}
camera_height: {CAM_HEIGHT}
camera_fovy_deg: {CAM_FOVY_DEG}
camera_tilt_down_deg: {CAM_TILT_DEG}
camera_fx: {fy:.6f}
camera_fy: {fy:.6f}
camera_cx: {CAM_WIDTH / 2.0}
camera_cy: {CAM_HEIGHT / 2.0}
imu_xyz_trunk: [{IMU_POS[0]}, {IMU_POS[1]}, {IMU_POS[2]}]
head_pitch_xyz_trunk: [{head[0]:.8g}, {head[1]:.8g}, {head[2]:.8g}]
camera_xyz_head: [{EYE_FWD}, 0.0, {EYE_UP}]
camera_pitch_rad: {tilt:.8g}
gyro_noise_density: {GYRO_NOISE_DENSITY}
accel_noise_density: {ACCEL_NOISE_DENSITY}
gyro_sample_stddev: {gyro_std:.8g}
accel_sample_stddev: {accel_std:.8g}
stand_height_m: {STAND_Z}
mesh_dir: {MESH_DIR.relative_to(ROOT)}
"""
    )
    print(f"wrote {OUT_DIR / 'model.sdf'}")
    print(f"joints locked at STAND: {stand}")


if __name__ == "__main__":
    main()
