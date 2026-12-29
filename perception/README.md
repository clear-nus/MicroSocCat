# SoCCat Gazebo VIO prototype

Private prototype of monocular visual-inertial odometry for SoCCat. SLAM is out of scope. The topic names and ground-truth split below are the path for a later mapper: VIO publishes `/ov_msckf/odomimu`, and a SLAM system can subscribe to the same camera and IMU topics.

This folder does not modify the `soccat_rl` submodule.

## Stack

| Piece | Pin |
|---|---|
| Ubuntu | 24.04 |
| ROS 2 | Jazzy |
| Gazebo | Harmonic (`gz sim` 8) |
| OpenVINS | `rpng/open_vins` at `69488123ed9362dd44b6f28e7f4680abbff1442b` |

OpenVINS is fetched at build time. It is not vendored here.

## Setup

```bash
git clone --recurse-submodules https://github.com/clear-nus/MicroSocCat.git
cd MicroSocCat
# apply the private perception commits locally; do not push them
bash perception/scripts/install_deps.sh
bash perception/scripts/install_openvins.sh
python3 perception/scripts/link_meshes.py
python3 perception/scripts/generate_soccat_sdf.py
python3 perception/scripts/generate_textures.py
python3 perception/scripts/write_openvins_calib.py
```

On this image, `/usr/bin/c++` is clang and does not find the GCC 14 `libstdc++`. The OpenVINS build uses `g++-13`.

## Run

```bash
DRIVE=loop MODE=mono bash perception/scripts/run_pipeline.sh
DRIVE=weave MODE=mono bash perception/scripts/run_pipeline.sh
```

That script starts Gazebo headless, records a loop drive to `perception/bags/loop_drive` (not committed), replays the bag through OpenVINS, and writes:

- `perception/eval/out/metrics.json`
- `perception/eval/out/trajectory.png`

Ground truth `/soccat/ground_truth/odom` is for evaluation only. OpenVINS receives `/soccat/imu` and `/soccat/camera/image`.

## Model notes

- SDF is generated from `soccat_rl/src/mjlab_microduck/robot/soccat_v15/robot_soccat.xml`.
- Joints are locked at the STAND pose. Walking is not ported.
- A physics diff-drive base moves the standing robot at about 0.16-0.26 m/s. VelocityControl was removed because the Gazebo IMU then reported gravity only, with no linear acceleration from the motion.
- A small vertical and pitch oscillation runs while the robot moves.
- Head camera: playground reference, 70 deg vertical FOV, 20 deg down, 640x480 at 20 Hz.
- Trunk IMU: `robot.yaml` site, 200 Hz, BMI088-class noise.
- Meshes are symlinked from the submodule by `link_meshes.py`.

## Initialization

OpenVINS needs a short still window, then motion. The recorded drive holds still, then changes speed so the IMU sees acceleration. Planar constant-velocity motion leaves monocular scale weakly observable.

After the IMU fix, monocular OpenVINS held scale on both the loop and weave drives. Stereo was not required. A loop that clipped room furniture, or a bob controller with unlimited effort, produced IMU spikes and divergence.

## WSL2

Use Ubuntu 24.04 on WSL2. WSLg can show the Gazebo GUI. Headless evaluation does not need a display:

```bash
gz sim -r -s --headless-rendering perception/worlds/soccat_room.sdf
```

Set `GZ_SIM_RESOURCE_PATH` to `perception/models:perception/worlds`.
