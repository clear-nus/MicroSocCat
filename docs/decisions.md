# Decision log

Newest first. One entry per decision: what, why, who, date.

| Date | Decision | Why | Status |
|---|---|---|---|
| 2026-12-20 | Every SoCCat policy has the same 68 inputs: sensing, twist, head (2), sit flag, body pose, gait clock ([`obs_contract.md`](../soccat_rl/docs/obs_contract.md)) | The robot can swap policies only if they all read the same inputs; older ones were converted without retraining | Done |
| 2026-12-20 | PROPOSED: our own small Python runtime in `runtime/`, instead of a fork of Pollen's or Open Duck's | Pollen's is about 200,000 lines of Rust with 14 joints and its servo ids built into the types; ours needs 16 joints, two servo makes and the playground's API. Servo and IMU register knowledge is taken from theirs | Proposed |
| 2026-12-13 | Robot model v1.5 in `robot.yaml` / `hardware/stl` (941.6 g: 15% infill, 1.2 mm shells, passive USB tail, collision on every part); sim model at `soccat_rl` `robot/soccat_v15` | Current design; v1.5 as exported weighed 1046.8 g | Done |
| 2026-12-13 | XL330 Position P Gain 400 (the XL330-M288-T factory default) | At 200 the v1.5 model cannot hold STAND under the BAM servo model; at 400 it stands with a 7-9 deg lean, torque far below the limit | Done |
| 2026-12-13 | Policy joint i -> servo through the lookup table `joint_map.yaml` (name, policy index, ctrl index, servo ID), written by the MJCF build | mjlab orders policy joints by MuJoCo joint order (the body tree), not by servo ID; on v1.4 the arms differ (servos 13, 15, 14, 16) | Done |
| 2026-12-03 | Umbrella repo with `soccat_rl` as a submodule fork of microduck_rl | Keeps upstream merges clean; non-training work lives outside the fork | Done |
| 2026-12-03 | `robot.yaml` at the root is the single robot description; sim gets a synced copy | Sim, runtime and tools must agree on joint order and signs | Done |
| 2026-12-03 | Joint index = servo ID - 1 (left leg, right leg, neck, left arm, right arm) | One ordering for sim, policy and bus | Superseded 2026-12-13 by `joint_map.yaml` |
| 2026-12-03 | Web sim as a separate `web/` app, client-side MuJoCo WASM + onnxruntime-web, deployed as an HF Space | Same approach as Pollen's microduck-simulator; no server to run | Planned |
| - | Runtime base: microduck runtime vs Open_Duck_Mini_Runtime | Depends on the compute board actually bought | Open |
