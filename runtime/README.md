# Runtime

Puts a trained model on the real SoCCat and drives it from a laptop.

```
laptop                                             robot (RK3566, 1 GB)
 language model + agent ─┐                          soccat.service
 control page (browser) ─┼─ ssh tunnel, heartbeat ─> API ─> 50 Hz loop ─> servo bus: 16 servos + IMU
 your scripts ───────────┘                                   model pack (ONNX)
```

The language model stays on the laptop: the 2B model alone needs more than the board's 1 GB. The robot's program uses about 70 MB.

**Status: not tried on a real robot.** Tested on a simulated one that answers the real servo protocols over a virtual serial
line, installed over ssh into a Linux container. See "Not checked yet".

## Use

From the repository's root, with `soccat_rl` set up (`docs/setup.md`):

```bash
alias soccat="uv run --project soccat_rl python runtime/soccat.py"
```

Once per board. Flash a 64-bit Linux with Python 3.11 or later (Armbian Minimal for the Radxa Zero 3W) and add your ssh key
(`ssh-copy-id`). `setup` also takes the system console off the servos' serial port on Armbian; restart the robot when it says so.

```bash
soccat setup user@robot                  # --port if the servos are not on /dev/ttyS2
#   our build (wiring diagram v0.3):  soccat setup user@robot --servo hd1910 --bus-volts 6
soccat push --main policies/soccat-v15/main.onnx --stairs policies/soccat-v15/stairs.onnx --kick policies/soccat-v15/kick.onnx
```

Once per build:

```bash
soccat set-id 7                          # one new servo alone on the bus; ids are in robot.yaml
soccat calibrate                         # motors off; asks you to move each joint, then to tilt the robot
soccat doctor                            # looks at everything, moves nothing
```

Every day:

```bash
soccat connect                           # control page on http://127.0.0.1:8765
soccat connect --agent                   # ... and the language model listens to the page's text box (--voice for the microphone)
soccat push --main better.onnx           # a new model. Nothing else changes
soccat rollback                          # the one before
```

`push` refuses a model made for other joints, another default pose or another robot version, and one whose inputs the runtime
does not know. It replays recorded inputs on the robot and compares the outputs with the laptop's, and goes back to the previous
version by itself if the new one does not start.

## What it does for safety

- Motors are off after every start. Only "Switch motors on" (`POST /arm`) turns them on: refused without calibration, with a low
  battery, a hot servo or a joint reading outside its range. It then eases to the default pose over 2 s.
- Stop means stand still. The laptop sends a heartbeat; 0.5 s without one and any walking stops, the robot keeps balancing.
- Motors go off when sensors are lost for 0.2 s, the model outputs an invalid number, it cannot get up within 30 s, or the battery
  is low / a servo is hot for 5 s (it sits down first).
- The API listens on the robot's loopback only. Whoever can log in over ssh can drive it, nobody else on the network.

## API

Same names and shapes as the playground (`soccat_rl/playground/api.py`), so the agent and scripts drive both: `GET /state`;
`POST /command /walk_to /turn /stop /sit /stand_up /wave /raise_hand /look /kick /stairs_mode /upper_pose /say /utter`, plus `/arm`, `/disarm`,
`/heartbeat` and `GET /joints`. Add `"wait": true` to wait for the end. What needs eyes (`go_to_object`, `push_object`, `chase_ball`, `climb`)
answers with an error.

`/walk_to` counts its own steps: distance is estimated from the asked speed, heading comes from the IMU. `/kick` kicks where it
stands; the ball must lie 6-10 cm ahead and 3-6 cm to the right.

The main model is lopsided: as trained it slides when it waves its right arm, freezes when told to step left or to walk with its
head turned right. For those the runtime runs it as its own mirror image; the table is in the pack when `manifest.json` next to
the model says `one_sided`. Packs built before this have no table: rebuild them. Told to walk without turning, it also steers back
to the heading it had, from the IMU, so it curves as much as the IMU's heading drifts. Both are checked in simulation only.

## Without a robot

```bash
soccat pack --main walk.onnx -o /tmp/pack
uv run --project soccat_rl python runtime/sim_robot.py --pack /tmp/pack --home /tmp/bot --view      # --kind hd1910 --motor hd1910-feetech --volts 6
SOCCAT_HOME=/tmp/bot PYTHONPATH=runtime uv run --project soccat_rl python -m soccat_runtime run --pack /tmp/pack
soccat connect --local --agent
uv run --project soccat_rl --with pytest pytest runtime/tests
```

## Not checked yet

- The real board: step time (0.6 ms of CPU per step on a laptop), Wi-Fi gaps against the 0.5 s limit, which serial port.
- Real servos. HD-1910: whether the gains written to registers 21-23 take effect at once, and its best P (simulation: 8 at
  7.4 V, 10 at 6 V, with D 0).
- The IMU board: id 200 on the servo bus, Microduck's data block. Feetech protocol (address 56, 15 bytes, as in microduck-replica)
  on HD-1910 buses, Dynamixel (address 124, 12 bytes) with XL330s; `imu: {protocol: dxl}` in `robot.yaml` for a Dynamixel-only
  board among HD-1910s. Qinmo's board counts turning differently: `imu: {gyro_dps: 0.06098}`. A wrong value here makes the
  robot shake or fall, so turn it by hand by 90 degrees and compare before the first walk.
- With a 6 V converter (`--bus-volts 6`) the servos cannot tell how full the battery is: nothing warns before it is empty.
- Getting up at 6 V. The models were trained for a battery straight on the servos (6.5-8.2 V). In simulation, from the floor with the
  motors just switched on, they get up within 15 s in 14 of 20 tries with HD-1910s at 6 V (18 of 20 at 7.4 V) and in 3 of 10 with
  XL330s (9 of 10). Walking, turning and sitting work at 6 V: asked for
  0.20 m/s, HD-1910s walk 0.15-0.18 (the same as at 7.4 V) and XL330s 0.16 (0.19 at 7.4 V).
- Sitting on the rump: the tilt alone does not show it, so the robot would not know it is down.

## Files

`soccat.py` laptop tool; `soccat_runtime/` what runs on the robot (`pack`, `bus`, `control`, `api`, `config`); `sim_robot.py` the
simulated robot; `soccat.service` the system service. The robot keeps its calibration in `~/soccat/robot.yaml`; updates never
touch it. A model's `pack.json` names every input block, so a new input layout (soccat_rl PR #7) is data, not code, as long as
the blocks are known to `pack.py`. Register numbers and startup settings follow Pollen's microduck (Apache-2.0).
