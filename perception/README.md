# SoCCat Gazebo VIO prototype

Prototype of monocular visual-inertial odometry for SoCCat. SLAM is out of scope. The topic names and ground-truth split below are the path for a later mapper: VIO publishes `/ov_msckf/odomimu`, and a SLAM system can subscribe to the same camera and IMU topics.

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
bash perception/scripts/install_deps.sh
bash perception/scripts/install_openvins.sh
python3 perception/scripts/link_meshes.py
python3 perception/scripts/generate_soccat_sdf.py
python3 perception/scripts/generate_textures.py
python3 perception/scripts/write_openvins_calib.py
```

OpenVINS is built with `g++-13`.

## Run

```bash
DRIVE=loop MODE=mono bash perception/scripts/run_pipeline.sh
DRIVE=weave MODE=mono bash perception/scripts/run_pipeline.sh
```

That script starts Gazebo headless, records the drive to `perception/bags/<drive>_<mode>` (not committed), replays the bag through OpenVINS, and writes:

- `perception/eval/out/<drive>_<mode>/metrics.json`
- `perception/eval/out/<drive>_<mode>/trajectory.png`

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

## Real robot notes

The simulation differs from the robot in ways that matter for VIO. None of this is handled yet.

- **Camera.** The real camera is likely an off-brand 8 MP Sony IMX219 with a 130 or 160 degree lens (to be confirmed). The simulated 70 degree vertical FOV and pinhole model will need updating, and a lens that wide likely needs a distortion model (the calibration here uses zero distortion).
- **IMU placement.** The only IMU is in the torso (IMU2DXL, which gives raw acceleration), while the camera is in the head. The head turns and swings while walking, so the camera-to-IMU transform is not constant. VIO needs the neck angles to track it, or a second IMU in the head. Gazebo locks the joints and the calibration uses one fixed transform, so this is untested.
- **Motion.** The simulated drive is gentler than walking: smooth wheels plus a small bob, with no foot impacts. Expect more vibration and motion blur on the robot, and do not read the simulated drift as a prediction for it.
