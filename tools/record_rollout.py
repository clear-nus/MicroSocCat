"""Run soccat_rl/scripts/infer_policy.py unmodified, headless: no window, no terminal.

The viewer is swapped for an offscreen renderer that writes an MP4 and stops after --seconds;
the keyboard is swapped for a timed key script. Everything else (BAM servos, command delay,
observation building, policy switching) is infer_policy.py's own code, so a policy that passes
here behaves the same in the interactive viewer. Prints UPRIGHT/FALLEN and exits 2 on a fall.

Run from soccat_rl/ (infer_policy.py uses repo-relative scene paths):

    cd soccat_rl
    MUJOCO_GL=egl uv run --with imageio --with imageio-ffmpeg python ../tools/record_rollout.py \
        --seconds 20 --video ../media/walk.mp4 --keys "0.1:up,0.1:up,8:left,14:right" \
        -- --walking ../policies/.cache/microduck-baseline/velstand.onnx --new-cmd-obs

Keys use infer_policy.py's names (up/down = forward speed, left/right = lateral, t, g, y, ...),
as <sim_seconds>:<key>. Press a key early (e.g. 0.1:up) rather than relying on --lin-vel-x:
with --new-cmd-obs the starting command only reaches the policy after the first key press.
MUJOCO_GL=egl renders without a display (Linux); on macOS leave it unset.
"""
from __future__ import annotations

import argparse
import importlib.util
import sys
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=10.0, help="sim seconds to run")
    ap.add_argument("--video", type=str, default=None, help="output .mp4 (omit for no video)")
    ap.add_argument("--fps", type=int, default=25)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--keys", type=str, default="",
                    help="comma list of <sim_seconds>:<key>, keys as infer_policy names them (up, left, t, g...)")
    ap.add_argument("--script", type=str, default="scripts/infer_policy.py")
    ap.add_argument("rest", nargs=argparse.REMAINDER, help="-- then infer_policy.py arguments")
    args = ap.parse_args()
    rest = args.rest[1:] if args.rest[:1] == ["--"] else args.rest

    key_events = []
    for item in filter(None, args.keys.split(",")):
        t, k = item.split(":", 1)
        key_events.append((float(t), k))
    key_events.sort()

    if not Path(args.script).is_file():
        print(f"{args.script} not found: run this from soccat_rl/ (see the docstring)", file=sys.stderr)
        return 1
    spec = importlib.util.spec_from_file_location("infer_policy", args.script)
    ip = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ip)

    clock = {"sim_t": 0.0}

    class ScriptedInput:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def get_keys(self):
            out = []
            while key_events and key_events[0][0] <= clock["sim_t"]:
                out.append(key_events.pop(0)[1])
            return out

    class OffscreenViewer:
        """Stands in for mujoco.viewer.Handle: infer_policy calls is_running(), sync(), user_scn."""

        def __init__(self, model, data, **_):
            self.model, self.data = model, data
            self.user_scn = mujoco.MjvScene(model, maxgeom=1000)
            self.frames = []
            self.renderer = None
            if args.video:
                model.vis.global_.offwidth = max(model.vis.global_.offwidth, args.width)
                model.vis.global_.offheight = max(model.vis.global_.offheight, args.height)
                self.renderer = mujoco.Renderer(model, args.height, args.width)
                self.cam = mujoco.MjvCamera()
                self.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
                self.cam.trackbodyid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "trunk_base")
                self.cam.distance, self.cam.elevation, self.cam.azimuth = 0.9, -20.0, 135.0
            self.next_frame_t = 0.0
            self.t0 = data.time

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            if self.renderer is not None:
                self.renderer.close()
            return False

        def is_running(self):
            clock["sim_t"] = self.data.time - self.t0
            return clock["sim_t"] < args.seconds

        def sync(self, *_, **__):
            t = self.data.time - self.t0
            if self.renderer is not None and t >= self.next_frame_t:
                self.renderer.update_scene(self.data, self.cam)
                self.frames.append(self.renderer.render().copy())
                self.next_frame_t += 1.0 / args.fps

    holder = {}

    def launch_passive(model, data, **kw):
        holder["v"] = OffscreenViewer(model, data, **kw)
        return holder["v"]

    ip.TerminalInput = ScriptedInput
    mujoco.viewer.launch_passive = launch_passive
    ip.mujoco.viewer.launch_passive = launch_passive
    ip.time.sleep = lambda *_: None  # run as fast as the CPU allows instead of real time

    sys.argv = ["infer_policy.py", *rest]
    wall0 = time.time()
    ip.main()
    wall = time.time() - wall0

    v = holder.get("v")
    if v is None:
        print("infer_policy exited before opening the viewer", file=sys.stderr)
        return 1
    d, m = v.data, v.model
    fj = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "trunk_base_freejoint")
    adr = m.jnt_qposadr[fj]
    pos, quat = d.qpos[adr:adr + 3], d.qpos[adr + 3:adr + 7]
    up_z = 1 - 2 * (quat[1] ** 2 + quat[2] ** 2)  # trunk z-axis . world z
    upright = up_z > 0.8 and pos[2] > 0.08
    print(f"[rollout] sim {v.data.time - v.t0:.1f}s in {wall:.1f}s wall; trunk xyz = "
          f"{pos[0]:+.3f} {pos[1]:+.3f} {pos[2]:.3f} m; upright cos = {up_z:.3f} "
          f"-> {'UPRIGHT' if upright else 'FALLEN'}")

    if args.video and v.frames:
        import imageio.v3 as iio
        Path(args.video).parent.mkdir(parents=True, exist_ok=True)
        iio.imwrite(args.video, np.stack(v.frames), fps=args.fps, codec="libx264")
        print(f"[rollout] wrote {len(v.frames)} frames -> {args.video}")
    return 0 if upright else 2


if __name__ == "__main__":
    sys.exit(main())
