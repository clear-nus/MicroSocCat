# Runtime

Code that runs on the robot: reads the IMU and servos, builds the observation, runs the ONNX policy at 50 Hz, writes position targets.

Not forked yet. The base depends on the compute board (see `docs/decisions.md`):

| Option | Stack | Fits if |
|---|---|---|
| [pollen-robotics/microduck](https://github.com/pollen-robotics/microduck) | Rust daemons, policy hot-swap, schema-2 manifests, OTA updates | The board is the RK3566 used by Microduck |
| [apirrone/Open_Duck_Mini_Runtime](https://github.com/apirrone/Open_Duck_Mini_Runtime) | Python, simpler | The board is a Pi Zero 2W, as in the v0.1 layout |

Once chosen, add it as a submodule here (`git submodule add <fork-url> runtime/<name>`).

## config/

Per-robot files, one per physical build. `soccat_01.yaml` is the template: servo zero offsets, IMU mounting, measured masses. Written by `tools/calibrate`, read by the runtime.

## Remarks

- The runtime must build the observation in exactly the order in the policy manifest, and map policy joint i to its servo through the model's lookup table `soccat_rl/src/mjlab_microduck/robot/soccat_v15/joint_map.yaml` (`policy` -> `servo`). Do not assume servo ID = i + 1: on v1.4 the arms are servos 13, 15, 14, 16.
- Microduck's runtime rehearsal path (`soccat_rl/scripts/infer_policy.py`) is the place to test a policy against the runtime's observation code before touching hardware.
