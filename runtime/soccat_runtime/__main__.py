"""python -m soccat_runtime run|check|doctor|calibrate|set-id (on the robot; `runtime/soccat.py` calls these over ssh)."""
from __future__ import annotations

import argparse
import json
import math
import os
import platform
import signal
import sys
import threading
import time
from pathlib import Path

import numpy as np

from . import config
from .bus import Body, BusError, Dxl2, IMU_ID, Port, Sts
from .pack import Pack, PackError

HOME = Path(os.environ.get("SOCCAT_HOME", "~/soccat")).expanduser()


def cmd_check(a):
    pack = Pack(a.pack)
    res = pack.check()
    print(json.dumps({"pack": pack.info(), "policies": res, "machine": platform.machine()}))
    slow = [r for r, v in res.items() if v["p99_ms"] > 6]
    if slow:
        sys.exit(f"too slow for a 20 ms loop on this computer: {', '.join(slow)}")


def cmd_run(a):
    from .api import Api, serve
    from .control import Refused, Robot
    pause = HOME / "pause"              # doctor / calibrate have the servo bus
    while pause.exists() and time.time() - pause.stat().st_mtime < 1800:
        time.sleep(0.5)
    pack, cfg = Pack(a.pack), config.load(a.config)
    pack.check()
    body = Body(**config.body_args(cfg, pack))
    robot = Robot(body, pack, *config.limits(cfg), cfg["calibrated"])
    found = body.scan()
    missing = [i for i in [*pack.servo_ids, IMU_ID] if i not in found]
    robot.log(f"pack {pack.name} {pack.version}; " + (f"NOT answering: {missing}" if missing else "all servos and the IMU answer"))
    try:
        body.torque(False)              # a restart after a crash must not leave it stiff
    except BusError as e:
        robot.log(str(e))
    stop = threading.Event()

    def reload(give_up_bus=False):
        if robot.mode != "limp":
            raise Refused("switch the motors off first: this restarts the robot's program")
        if give_up_bus:
            pause.touch()
        threading.Timer(0.2, stop.set).start()
        return {"restarting": True}
    srv = serve(Api(robot, pack, reload), port=a.port)
    for s in (signal.SIGTERM, signal.SIGINT):
        signal.signal(s, lambda *_: stop.set())
    robot.log(f"ready on 127.0.0.1:{a.port}; motors off")
    robot.run(stop)
    srv.shutdown()
    robot.disarm("shutting down")
    body.close()


def _body(a):
    pack, cfg = Pack(a.pack), config.load(a.config)
    return pack, cfg, Body(**config.body_args(cfg, pack))


def cmd_doctor(a):
    """Look, touch nothing: no torque, no settings written."""
    bad = []

    def say(ok, text):
        print(("  ok    " if ok else "  WRONG ") + text)
        if not ok:
            bad.append(text)
    mem = {k: int(v.split()[0]) // 1024 for k, v in (x.split(":", 1) for x in open("/proc/meminfo")) if k in ("MemTotal", "MemAvailable")}
    print(f"computer: {platform.machine()}, Python {platform.python_version()}, {mem['MemTotal']} MB memory, {mem['MemAvailable']} MB free")
    say(mem["MemAvailable"] > 150, "at least 150 MB of memory free")
    pack = Pack(a.pack)
    for role, r in pack.check().items():
        say(r["p99_ms"] < 6, f"model {role}: same answers as on the laptop, {r['median_ms']} ms per step (worst {r['p99_ms']})")
    cfg = config.load(a.config)
    say(cfg["calibrated"], "calibrated")
    try:
        body = Body(**config.body_args(cfg, pack))
    except BusError as e:
        say(False, str(e))
        sys.exit(1)
    found = body.scan()
    for n, i in zip(pack.joints, pack.servo_ids):
        if i not in found:
            say(False, f"servo {i} ({n}) does not answer")
    say(IMU_ID in found, f"IMU answers (id 200, {'Feetech' if body.imu_at[2] == 15 else 'Dynamixel'} protocol)")
    if len(found) == len(pack.servo_ids) + 1:
        ms, fails, s = [], 0, None
        for _ in range(150):
            t = time.perf_counter()
            try:
                s = body.read()
            except BusError:
                fails += 1
            ms.append((time.perf_counter() - t) * 1e3)
            time.sleep(0.005)
        say(fails <= 1, f"150 reads of everything: {fails} failed, {np.median(ms):.1f} ms each (worst {max(ms):.1f})")
        say(np.percentile(ms, 95) < 12, "reads fit in the 20 ms loop")
        h = body.slow()
        safety = config.limits(cfg)[0]
        say(h.volts >= safety["min_volts"], f"servo supply {h.volts:.1f} V (needs {safety['min_volts']:g})")
        say(max(h.temps) < safety["max_temp_c"], f"hottest servo {max(h.temps)} deg C")
        if s is not None:
            print(f"  IMU   gravity {[round(float(v), 2) for v in s.gravity]} (upright is [0, 0, -1]), turning {[round(float(v), 2) for v in s.gyro]} rad/s")
            for n, p, lo, hi in zip(pack.joints, s.pos, pack.low, pack.high):
                if not lo - 0.1 <= p <= hi + 0.1:
                    say(False, f"{n} reads {math.degrees(p):.0f} deg, outside {math.degrees(lo):.0f} to {math.degrees(hi):.0f}")
    body.close()
    print("all good" if not bad else f"{len(bad)} problem(s)")
    sys.exit(1 if bad else 0)


def positive(name, axis) -> str:
    """Which way is positive, in words, for a part that hangs down from its joint (axis: x forward, y left, z up)."""
    x, y, z = axis
    if name == "head_pitch":
        return "nod the face DOWN" if y > 0 else "nod the face UP"
    if name.endswith("ankle"):
        return "point the toes DOWN" if y > 0 else "pull the toes UP"
    if abs(z) > 0.7:
        return "turn it LEFT seen from above" if z > 0 else "turn it RIGHT seen from above"
    if abs(y) > 0.7:
        return "swing its lower end BACKWARD" if y > 0 else "swing its lower end FORWARD"
    return "swing its lower end to the robot's LEFT" if x > 0 else "swing its lower end to the robot's RIGHT"


def cmd_calibrate(a):
    """Guided, motors off: which way each servo counts, where its zero is, how the IMU sits."""
    pack, cfg = Pack(a.pack), config.load(a.config)
    cfg["directions"], cfg["zero_offsets"], cfg["imu_mount"] = {}, {}, config.DEFAULT["imu_mount"]
    body = Body(**config.body_args(cfg, pack))
    missing = [i for i in [*pack.servo_ids, IMU_ID] if i not in body.scan()]
    if missing:
        sys.exit(f"these do not answer: {missing}. Fix the wiring or ids first.")
    body.torque(False)

    def read():
        """One lost answer must not throw away the joints already done."""
        for left in range(9, -1, -1):
            try:
                return body.read()
            except BusError:
                if not left:
                    raise
                time.sleep(0.02)

    def still():
        while True:
            pos, g = [], []
            for _ in range(25):
                s = read()
                pos.append(s.pos)
                g.append(s.gravity)
                time.sleep(0.02)
            if np.ptp(pos, axis=0).max() < 0.03:
                return np.mean(pos, axis=0), np.mean(g, axis=0) / np.linalg.norm(np.mean(g, axis=0))
            print("  hold still ...")
    print("Motors are off; move the joints by hand. Put the robot on its stand, trunk level.\n")
    input("1. Every joint at its zero: legs straight down, arms down, head straight. Enter when ready. ")
    zero, _ = still()
    speed, sign = [], {}
    print("\n2. One joint at a time: move it the way described, at least 8 degrees, and leave it there.")
    for k, (n, i) in enumerate(zip(pack.joints, pack.servo_ids)):
        words = positive(n, pack.meta["robot"]["joints"][k]["axis"])
        print(f"   {n} (servo {i}): {words} ", end="", flush=True)
        start, last, ds, vint, t0 = still()[0], None, 0.0, 0.0, time.monotonic()
        while True:
            s = read()
            now = time.monotonic()
            if last is not None:
                vint += float(s.vel[k]) * (now - last)
            last, d = now, s.pos - start
            j = int(np.abs(d).argmax())
            if abs(d[j]) > math.radians(7) and np.abs(s.vel).max() < 0.05:
                break
            if now - t0 > 120:
                sys.exit("\nno movement seen")
            time.sleep(0.01)
        if j != k:
            sys.exit(f"\nservo {pack.servo_ids[j]} ({pack.joints[j]}) moved instead: its id is wrong, or you moved the wrong joint.")
        sign[i] = 1 if d[k] > 0 else -1
        if abs(vint) > 1e-3:
            speed.append(abs(d[k] / vint))
        print("ok" if sign[i] > 0 else "ok (counts backwards)")
    if cfg["servo"]["kind"] == "hd1910" and speed:
        unit = cfg["servo"]["hd1910_speed_steps"] * float(np.median(speed))
        cfg["servo"]["hd1910_speed_steps"] = 50 if unit > 7 else 1
        print(f"   speed unit: {cfg['servo']['hd1910_speed_steps']} step(s)/s (measured {unit:.1f})")
    input("\n3. Robot upright, trunk level. Enter when ready. ")
    g1 = still()[1]
    input("4. Tilt the whole robot about 45 degrees NOSE DOWN and hold it. Enter when ready. ")
    g2 = still()[1]
    z = -g1                                    # trunk axes as seen by the sensor
    x = g2 - (g2 @ z) * z
    if not 0.3 < np.linalg.norm(x) < 0.98:
        sys.exit("that was not about 45 degrees; start again")
    x /= np.linalg.norm(x)
    cfg["imu_mount"] = [[round(float(v), 5) for v in r] for r in (x, np.cross(z, x), z)]
    cfg["directions"] = sign
    cfg["zero_offsets"] = {i: round(float(sign[i] * zero[k]), 5) for k, i in enumerate(pack.servo_ids)}
    cfg["calibrated"] = True
    body.close()
    config.save(a.config, cfg)
    print(f"\nsaved {a.config}. Now run doctor, then watch the numbers while you move each joint.")


def cmd_set_id(a):
    """Give one new servo (alone on the bus) its id. XL330s arrive as id 1 at 57 600 baud, Feetech at 1 Mbit/s."""
    proto = Dxl2 if a.kind == "xl330" else Sts
    for baud in ((57600, 1_000_000) if a.kind == "xl330" else (1_000_000,)):
        b = Body.__new__(Body)
        b.kind, b.proto, b.timeout, b.buf, b.has_imu = a.kind, proto, 0.02, bytearray(), False
        from .bus import Health
        b.health, b.port = Health(), Port(a.port, baud)
        found = b.scan(range(1, 20))
        if found:
            break
        b.port.close()
    else:
        sys.exit("no servo answers. Is it powered, and the only one connected?")
    if found != [a.old]:
        sys.exit(f"expected only servo {a.old}, found {found}: connect just the new one (or pass --old)")
    if a.kind == "xl330":
        b.put(a.old, 64, 0, 1)
        if a.new != a.old:
            b.put(a.old, 7, a.new, 1)
        if baud != 1_000_000:
            b.port.write(proto.write(a.new, 8, b"\x03"))
    else:
        b.put(a.old, 40, 0, 1)
        b.put(a.old, 55, 0, 1)
        b.port.write(proto.write(a.old, 5, bytes([a.new])))
        time.sleep(0.1)
        b.put(a.new, 55, 1, 1)
    time.sleep(0.2)
    b.port.close()
    b.port = Port(a.port)
    sys.exit(0 if b.scan([a.new]) and not print(f"servo {a.old} is now {a.new}") else "the servo did not come back with its new id")


def main():
    ap = argparse.ArgumentParser(prog="soccat_runtime", description=__doc__)
    ap.add_argument("--config", default=str(HOME / "robot.yaml"))
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, f in (("run", cmd_run), ("check", cmd_check), ("doctor", cmd_doctor), ("calibrate", cmd_calibrate)):
        p = sub.add_parser(name)
        p.add_argument("--pack", default=str(HOME / "current"))
        p.set_defaults(f=f)
        if name == "run":
            p.add_argument("--port", type=int, default=8765)
    p = sub.add_parser("set-id")
    p.add_argument("new", type=int)
    p.add_argument("--old", type=int, default=1)
    p.add_argument("--kind", default="xl330", choices=("xl330", "hd1910"))
    p.add_argument("--port", default="/dev/ttyS2")
    p.set_defaults(f=cmd_set_id)
    a = ap.parse_args()
    try:
        a.f(a)
    except (PackError, BusError, ValueError) as e:
        sys.exit(f"error: {e}")


if __name__ == "__main__":
    main()
