#!/usr/bin/env python3
"""Write OpenVINS Kalibr-style calibration from the Gazebo sensor frames.

OpenVINS T_imu_cam is the camera pose in the IMU frame:
  p_I = R_CtoI * p_C + p_CinI
Camera frame is the ROS optical frame: x right, y down, z forward.
IMU frame is the trunk frame: x forward, y left, z up.

Sensor positions, camera tilt, resolution and field of view come from
models/soccat/sensor_frames.yaml, written by generate_soccat_sdf.py.
"""

from __future__ import annotations

import math
from pathlib import Path

from sensor_frames import load_sensor_frames

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "vio" / "config"

FRAMES = load_sensor_frames()
IMU = FRAMES["imu_xyz_trunk"]
HEAD = FRAMES["head_pitch_xyz_trunk"]  # head_pitch origin in trunk at STAND
EYE = [h + e for h, e in zip(HEAD, FRAMES["camera_xyz_head"])]
TILT = math.radians(FRAMES["camera_tilt_down_deg"])
W, H = int(FRAMES["camera_width"]), int(FRAMES["camera_height"])
FOVY = math.radians(FRAMES["camera_fovy_deg"])
FY = (H / 2.0) / math.tan(FOVY / 2.0)
FX = FY
# Accelerometer bias random walk (m/s^3/sqrt(Hz)), BMI088 class. OpenVINS's EuRoC default of 3e-3 lets the filter
# explain real acceleration as bias change, and monocular VIO takes its scale from that acceleration: replaying the
# same drives, 3e-3 overestimated the scale by about 2 percentage points more than this value.
ACCEL_RANDOM_WALK = 4.0e-4

# Optical axes in the trunk/IMU frame.
z = (math.cos(TILT), 0.0, -math.sin(TILT))
x = (0.0, -1.0, 0.0)
# y = z cross x
y = (
    z[1] * x[2] - z[2] * x[1],
    z[2] * x[0] - z[0] * x[2],
    z[0] * x[1] - z[1] * x[0],
)
# R_CtoI columns are optical axes in IMU frame
R = (
    (x[0], y[0], z[0]),
    (x[1], y[1], z[1]),
    (x[2], y[2], z[2]),
)
p = (EYE[0] - IMU[0], EYE[1] - IMU[1], EYE[2] - IMU[2])


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "kalibr_imu_chain.yaml").write_text(
        f"""%YAML:1.0

imu0:
  T_i_b:
    - [1.0, 0.0, 0.0, 0.0]
    - [0.0, 1.0, 0.0, 0.0]
    - [0.0, 0.0, 1.0, 0.0]
    - [0.0, 0.0, 0.0, 1.0]
  accelerometer_noise_density: 2.0000e-3
  accelerometer_random_walk: {ACCEL_RANDOM_WALK:.4e}
  gyroscope_noise_density: 1.5000e-04
  gyroscope_random_walk: 1.9393e-05
  rostopic: /soccat/imu
  time_offset: 0.0
  update_rate: 200.0
  model: "kalibr"
  Tw:
    - [1.0, 0.0, 0.0]
    - [0.0, 1.0, 0.0]
    - [0.0, 0.0, 1.0]
  R_IMUtoGYRO:
    - [1.0, 0.0, 0.0]
    - [0.0, 1.0, 0.0]
    - [0.0, 0.0, 1.0]
  Ta:
    - [1.0, 0.0, 0.0]
    - [0.0, 1.0, 0.0]
    - [0.0, 0.0, 1.0]
  R_IMUtoACC:
    - [1.0, 0.0, 0.0]
    - [0.0, 1.0, 0.0]
    - [0.0, 0.0, 1.0]
  Tg:
    - [0.0, 0.0, 0.0]
    - [0.0, 0.0, 0.0]
    - [0.0, 0.0, 0.0]
"""
    )
    rows = []
    for i in range(3):
        rows.append(
            "    - [{:.8f}, {:.8f}, {:.8f}, {:.8f}]".format(R[i][0], R[i][1], R[i][2], p[i])
        )
    rows.append("    - [0.0, 0.0, 0.0, 1.0]")
    (OUT / "kalibr_imucam_chain.yaml").write_text(
        f"""%YAML:1.0

cam0:
  T_imu_cam:
{chr(10).join(rows)}
  cam_overlaps: []
  camera_model: pinhole
  distortion_coeffs: [0.0, 0.0, 0.0, 0.0]
  distortion_model: radtan
  intrinsics: [{FX:.6f}, {FY:.6f}, {W / 2.0:.3f}, {H / 2.0:.3f}]
  resolution: [{W}, {H}]
  rostopic: /soccat/camera/image
"""
    )
    print(f"wrote OpenVINS calib in {OUT}")
    print("T_imu_cam p_CinI", p)
    print("R_CtoI", R)


if __name__ == "__main__":
    main()
