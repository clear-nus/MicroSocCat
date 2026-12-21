"""The 50 Hz loop and what it can be asked to do. The only code that moves the robot.

States: limp (torque off, the state after every start) -> arming (2 s ramp to the default pose) -> on -> limp.
Nothing but arm() switches the torque on. While on, the policy always runs: "stop" means stand still, not let go.
"""
from __future__ import annotations

import collections
import itertools
import math
import threading
import time

import numpy as np

from .bus import BusError, Sensors

ARM_S = 2.0
READ_FAILS_MAX = 10             # 0.2 s without sensors: let go
FALL_COS, UP_COS = 0.5, math.cos(math.radians(25))
GETUP_S = 30.0                  # give up and go limp
MIN_SPEED, MIN_TURN = 0.11, 0.3     # the gait stands still for less
IN_PLACE = ("sit", "stand_up", "wave", "raise_hand")      # these do not need it to stand up first
HEAD_RIGHT_MAX, HEAD_START_S = -0.30, 0.6   # rad, s
# told to walk without turning, it steers back to the way it faced (alone the walker curves 2-4 deg/s)
HOLD_P, HOLD_I, HOLD_MAX = 1.5, 0.5, 0.4                # rad/s per rad, per rad s; rad/s at most
HOLD_SETTLE_S, HOLD_LET_GO = 0.3, math.radians(60)      # wait after a turn; turned further than this by hand: take the new heading
RAISE_S = 4.0
UPPER = ("neck_yaw", "head_pitch", "left_shoulder_pitch", "left_shoulder_roll", "right_shoulder_pitch", "right_shoulder_roll")
WAVE_S, WAVE_UP_S = 4.4, 1.2
KICK_HOLD_S, KICK_S, KICK_AFTER_S = 0.4, 1.5, 1.0


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


class Refused(Exception):
    """The request makes no sense now; the text says why."""


class Action:
    _ids = itertools.count(1)

    def __init__(self, kind, params, timeout):
        self.id, self.kind, self.params, self.timeout = next(self._ids), kind, params, timeout
        self.status, self.message, self.t0, self.dont_stop, self.falls = "running", "", None, False, 0
        self.done = threading.Event()

    def finish(self, status, message=""):
        if self.status == "running":
            self.status, self.message = status, message
            self.done.set()

    def info(self, now):
        return {"id": self.id, "kind": self.kind, "params": self.params, "status": self.status, "message": self.message,
                "elapsed_s": round(now - self.t0, 2) if self.t0 is not None else 0.0}


class Robot:
    def __init__(self, body, pack, safety: dict, odometry: dict, calibrated: bool = True, clock=time.monotonic):
        self.body, self.pack, self.safety, self.gain, self.calibrated, self.clock = body, pack, safety, odometry, calibrated, clock
        self.lock = threading.RLock()
        self.dt = 1.0 / pack.hz
        self.events = collections.deque(maxlen=100)
        self.mode, self.why_limp = "limp", "just started"
        self.main = pack.policies["main"]
        self.driving = self.main
        self.sensors: Sensors | None = None
        self.read_fails, self.total_fails = 0, 0
        self.cmd = np.zeros(3, np.float32)
        self.go_t: float | None = None          # since when it has been told to move
        self.hold: list | None = None           # [since, heading or None, summed error] while told to walk straight
        self.action: Action | None = None
        self.last_action_info: Action | None = None
        self.sit, self.stairs_mode = False, False
        self.posture_t = 0.0
        self.fallen, self.fallen_t, self.up_t = False, 0.0, None
        self.xy, self.stops, self.contact = np.zeros(2), 0, -1e9
        self.upper, self.upper_until, self.upper_now = {}, 0.0, None
        self.upper_idx = [pack.joints.index(n) for n in UPPER]
        self.target = pack.default.copy()
        self.ticks, self.late, self.work_ms, self.slow_t, self.bad_power, self.hot = 0, 0, collections.deque(maxlen=500), 0.0, 0, 0
        self.t_start = clock()

    # -- requests (any thread) ----------------------------------------------------------------------
    def log(self, text):
        self.events.append((round(self.clock() - self.t_start, 1), text))
        print(f"[{self.clock() - self.t_start:8.1f}] {text}", flush=True)

    def touch(self):
        self.contact = self.clock()

    def arm(self) -> dict:
        with self.lock:
            if self.mode != "limp":
                return {"mode": self.mode}
            if not self.calibrated:
                raise Refused("this robot is not calibrated: run `soccat.py calibrate` first")
            if self.sensors is None or self.read_fails:
                raise Refused(f"no sensor data ({self.why_limp}); run doctor")
            h = self.body.slow()
            if h.volts and h.volts < self.safety["min_volts"]:
                raise Refused(f"servo supply too low: {h.volts:.1f} V (needs {self.safety['min_volts']:g})")
            if max(h.temps, default=0) >= self.safety["max_temp_c"]:
                raise Refused(f"a servo is too hot: {max(h.temps)} deg C")
            far = [n for n, p, lo, hi in zip(self.pack.joints, self.sensors.pos, self.pack.low, self.pack.high)
                   if p < lo - 0.35 or p > hi + 0.35]
            if far:
                raise Refused(f"joints read far outside their range: {', '.join(far)}. Wrong servo id, direction or zero?")
            self.body.setup()
            self.start_pos = self.sensors.pos.copy()
            self.body.write(self.start_pos)          # hold where it is: no jump when the torque comes on
            try:
                self.body.torque(True)
            except BusError:
                self._limp("not every servo switched on")
                raise
            self.mode, self.arm_t, self.sit, self.fallen = "arming", self.clock(), False, False
            self.action = None
            self.cmd[:] = 0
            self.upper, self.upper_now = {}, None
            self.log("armed: moving to the default pose")
            return {"mode": self.mode}

    def _limp(self, why):
        self.mode, self.why_limp = "limp", why
        for a in (self.action,):
            if a:
                a.finish("failed", why)
        self.action = None
        self.cmd[:] = 0
        for _ in range(3):
            try:
                self.body.torque(False)
                break
            except BusError as e:
                err = e
        else:
            self.log(f"TORQUE OFF NOT CONFIRMED: {err}")
        self.log(f"limp: {why}")

    def disarm(self, why="asked to") -> dict:
        with self.lock:
            self._limp(why)
            return {"mode": self.mode}

    def stop(self, why="stop") -> dict:
        with self.lock:
            self.stops += 1
            if self.action:
                self._end("cancelled", why)
            self.cmd[:] = 0
            return {"stopped": True}

    def start(self, a: Action) -> Action:
        with self.lock:
            if self.mode != "on":
                raise Refused(f"the robot is {self.mode}" + (f" ({self.why_limp}): arm it first" if self.mode == "limp" else ""))
            if self.fallen and a.kind not in ("stand_up", "get_up"):
                raise Refused("the robot has fallen and is getting up")
            if self.action:
                self._end("cancelled", "something else was asked for")
            a.t0, self.action = self.clock(), a
            return a

    def _end(self, status, message=""):
        a, self.action = self.action, None
        self.cmd[:] = 0
        if a.kind in ("wave", "raise_hand"):                     # cut short, the arm comes down
            self.upper = {n: v for n, v in self.upper.items() if not n.startswith(a.params["arm"])}
        a.finish(status, message)
        self.last_action_info = a
        self.log(f"{a.kind}: {a.status} {a.message}".rstrip())

    # actions: each has a step function f(now, t) -> (vx, vy, wz), which may call self._end
    def command(self, vx, vy, wz, duration) -> Action:
        if not 0 < duration <= 60:
            raise Refused("duration must be between 0 and 60 s")
        a = Action("command", {"vx": vx, "vy": vy, "wz": wz, "duration_s": duration}, duration)
        a.step = lambda now, t: (vx, vy, wz)
        return self.start(a)

    def walk_to(self, x, y, heading=None, frame="world", tol=0.05, speed=0.2) -> Action:
        with self.lock:
            yaw = self.yaw
            c, s = math.cos(yaw), math.sin(yaw)
            goal = self.xy + (x * c - y * s, x * s + y * c) if frame == "robot" else np.array([x, y], float)
            if heading is not None and frame == "robot":
                heading += yaw
        a = Action("walk_to", {"x": round(float(goal[0]), 3), "y": round(float(goal[1]), 3)}, 60.0)
        a.arrived = False

        def step(now, t):
            d, yaw = goal - self.xy, self.yaw
            c, s = math.cos(yaw), math.sin(yaw)
            fx, ly = c * d[0] + s * d[1], -s * d[0] + c * d[1]
            dist, bearing = math.hypot(fx, ly), math.atan2(ly, fx)
            if a.arrived or dist < tol:
                a.arrived = True
                e = 0.0 if heading is None else wrap(heading - yaw)
                if abs(e) < 0.08:
                    return self._end("done", "arrived (by its own estimate)")
                return 0, 0, np.clip(2 * e, -0.8, 0.8)
            if abs(bearing) > 0.6 and dist > 0.15:
                return 0, 0, np.clip(2 * bearing, -0.8, 0.8)
            vx, vy = np.clip(1.5 * fx, -0.1, speed), np.clip(1.5 * ly, -0.1, 0.1)
            v = math.hypot(vx, vy)
            if v < MIN_SPEED:
                vx, vy = vx * MIN_SPEED / v, vy * MIN_SPEED / v
            return vx, vy, np.clip(1.5 * bearing, -0.6, 0.6) if dist > 0.15 else 0.0
        a.step = step
        return self.start(a)

    def turn(self, heading, relative) -> Action:
        a = Action("turn", {"heading_deg": round(math.degrees(heading), 1), "relative": relative}, 25.0)
        with self.lock:
            left = heading if relative else wrap(heading - self.yaw)
            last = self.yaw

        def step(now, t):
            nonlocal left, last
            left, last = left - wrap(self.yaw - last), self.yaw
            if abs(left) < 0.06:
                return self._end("done", f"heading error {math.degrees(left):+.0f} deg")
            w = np.clip(2 * left, -0.8, 0.8)
            return 0, 0, math.copysign(max(abs(w), MIN_TURN), w)
        a.step = step
        return self.start(a)

    def set_sit(self, sit: bool) -> Action:
        if sit and self.main.sit_index is None:
            raise Refused("this model cannot sit")
        a = Action("sit" if sit else "stand_up", {}, 10.0)
        began = None

        def step(now, t):
            nonlocal began
            if began is None and (not sit or t > 0.6):       # come to a halt first
                began, self.posture_t, self.sit = now, now, sit
            if began is not None and now - began > 2.5 and self.upright(now):
                return self._end("done", "sitting (crouched)" if sit else "standing")
            return 0, 0, 0
        a.step = step
        return self.start(a)

    def wave(self, arm="right") -> Action:
        if arm not in ("left", "right"):
            raise Refused("arm must be left or right")
        a = Action("wave", {"arm": arm}, 10.0)

        def step(now, t):
            if t > WAVE_S:
                return self._end("done", "waved")
            up = min(max(min(t, WAVE_S - t) / WAVE_UP_S, 0.0), 1.0)
            up = up * up * (3 - 2 * up)
            swing = 0.35 * math.sin(2 * math.pi * 1.3 * (t - WAVE_UP_S)) if WAVE_UP_S < t < WAVE_S - WAVE_UP_S else 0.0
            self.set_upper({f"{arm}_shoulder_pitch": 2.3 * up, f"{arm}_shoulder_roll": 0.45 * up + swing}, 0.2)
            return 0, 0, 0
        a.step = step
        return self.start(a)

    def raise_hand(self, arm="right") -> Action:
        if arm not in ("left", "right"):
            raise Refused("arm must be left or right")
        a = Action("raise_hand", {"arm": arm}, 10.0)

        def step(now, t):
            if t > RAISE_S:
                return self._end("done", "arm raised and lowered")
            up = min(max(min(t, RAISE_S - t) / WAVE_UP_S, 0.0), 1.0)
            up = up * up * (3 - 2 * up)
            self.set_upper({f"{arm}_shoulder_pitch": 2.3 * up, f"{arm}_shoulder_roll": 0.2 * up}, 0.2)
            return 0, 0, 0
        a.step = step
        return self.start(a)

    def look(self, yaw: float, pitch: float, seconds: float) -> dict:
        """Point the head (rad; + = left, + = down) for a while, standing or walking."""
        return self.set_upper({"neck_yaw": yaw, "head_pitch": pitch}, min(60.0, max(0.0, seconds)))

    def kick(self) -> Action:
        """The trained right-foot kick, where it stands: the ball must lie 6-10 cm ahead, 3-6 cm to the right."""
        if "kick" not in self.pack.policies:
            raise Refused("this pack has no kick model")
        a = Action("kick", {"foot": "right"}, 10.0)

        def step(now, t):
            if t > KICK_HOLD_S + KICK_S + KICK_AFTER_S:
                return self._end("done", "kicked; whether it hit a ball is not known")
            return 0, 0, 0
        a.step = step
        return self.start(a)

    def set_upper(self, pose: dict, seconds: float):
        bad = [n for n in pose if n not in UPPER]
        if bad:
            raise Refused(f"unknown joint(s) {bad}; use {list(UPPER)}")
        with self.lock:
            self.upper.update({n: float(v) for n, v in pose.items()})
            self.upper_until = self.clock() + seconds

    # -- state ---------------------------------------------------------------------------------------
    @property
    def yaw(self) -> float:
        return float(self.sensors.yaw) if self.sensors else 0.0

    def upright(self, now=None) -> bool:
        return self.sensors is not None and -self.sensors.gravity[2] > UP_COS

    def posture(self) -> str:
        return "sit" if self.sit else "stand"

    # -- the loop ------------------------------------------------------------------------------------
    def tick(self):
        """One control step."""
        with self.lock:
            now = self.clock()
            try:
                self.sensors, self.read_fails = self.body.read(), 0
            except BusError as e:
                self.read_fails += 1
                self.total_fails += 1
                if self.read_fails == 1 or self.read_fails % 250 == 0:
                    self.log(f"sensor read failed: {e}")
                if self.mode != "limp" and self.read_fails >= READ_FAILS_MAX:
                    self._limp(f"lost the sensors: {e}")
                elif self.mode == "limp":
                    self.why_limp = str(e)
                if self.mode == "limp" or self.sensors is None:
                    return
            if now - self.slow_t > 1.0:
                self.slow_t = now
                self._watch_power()
            if self.mode == "limp":
                return
            if self.mode == "arming":
                k = min(1.0, (now - self.arm_t) / ARM_S)
                self._send(self.start_pos + (self.pack.default - self.start_pos) * k * k * (3 - 2 * k))
                if k >= 1.0:
                    self.mode, self.driving = "on", self.main
                    self.main.reset()
                    self.log("on: the policy is in control")
                return
            self._falls(now)
            self._act(now)

    def _watch_power(self):
        h = self.body.slow()
        self.bad_power = self.bad_power + 1 if 0 < h.volts < self.safety["min_volts"] else 0
        self.hot = self.hot + 1 if max(h.temps, default=0) >= self.safety["max_temp_c"] else 0
        if self.mode != "limp" and max(self.bad_power, self.hot) >= 5:    # 5 s in a row: not just a step's current peak
            why = f"servo supply low ({h.volts:.1f} V)" if self.bad_power >= 5 else f"servo hot ({max(h.temps)} deg C)"
            if not self.sit and not self.fallen and self.main.sit_index is not None:
                self.log(f"{why}: sitting down")
                if self.action:
                    self._end("failed", why)
                self.sit, self.posture_t, self.cmd[:] = True, self.clock(), 0
                self.bad_power = self.hot = 2        # 3 s to sit, then let go
            else:
                self._limp(why)

    def _falls(self, now):
        c = -float(self.sensors.gravity[2])
        if not self.fallen and c < FALL_COS:
            self.fallen, self.fallen_t, self.up_t, self.sit = True, now, None, False
            self.cmd[:] = 0
            self.log("fell over" + ("; getting up" if self.main.gets_up else ""))
            a = self.action
            if a:
                a.falls += 1
                if not a.dont_stop or a.falls >= 5 or not self.main.gets_up:
                    self._end("failed", "robot fell")
            if not self.main.gets_up:
                self._limp("fell, and this model does not get up")
        elif self.fallen:
            self.up_t = (self.up_t or now) if c > UP_COS else None
            if self.up_t and now - self.up_t > 0.6:
                self.fallen = False
                self.log(f"up again after {now - self.fallen_t:.1f} s")
            elif now - self.fallen_t > GETUP_S:
                self._limp("could not get up")

    def _act(self, now):
        if self.mode != "on":
            return
        s, a = self.sensors, self.action
        moving = self.action is not None and self.action.kind not in IN_PLACE
        if moving and now - self.contact > self.safety["link_timeout_s"]:
            self._end("failed", "lost contact with the laptop")
            self.log("link lost: standing still")
            a = None
        standing_up = False
        if a and not self.fallen:
            if self.sit and a.kind not in IN_PLACE:      # asked to go somewhere: stand up first
                self.sit, self.posture_t = False, now
            standing_up = now - self.posture_t < 2.0 and a.kind not in IN_PLACE
            if standing_up:
                a.t0 = now
            elif now - a.t0 > a.timeout:
                self._end(*(("done", "duration elapsed") if a.kind == "command" else ("failed", "timed out")))
                a = None
            else:
                c = a.step(now, now - a.t0)
                if c is None:
                    a = None
                else:
                    lim = self.main.limits
                    self.cmd = np.array([np.clip(v, *lim[k]) for v, k in zip(c, ("vx", "vy", "wz"))], np.float32)
        if self.fallen or a is None or standing_up:
            self.cmd[:] = 0
        sensed = (s.gyro, s.gravity, s.pos - self.pack.default, s.vel)
        offsets = None
        if a and a.kind == "kick" and not self.fallen:
            t = now - a.t0
            if t < KICK_HOLD_S:
                offsets = np.zeros(len(self.pack.joints), np.float32)
                self.pack.policies["kick"].reset()
            elif t < KICK_HOLD_S + KICK_S:
                offsets = self.pack.policies["kick"].act(*sensed, np.zeros(3), dt=self.dt)
                self.main.reset()
        if offsets is None:
            stairs = self.stairs_mode and "stairs" in self.pack.policies and not self.fallen and not self.sit and self.cmd[0] > -0.03
            p = self.pack.policies["stairs"] if stairs else self.main
            if p is not self.driving:
                p.take_over(self.driving)
                self.driving = p
            if p.mirror is not None:
                p.mirrored = self._pick_side(p.mirrored, now)
            offsets = p.act(*sensed, self._hold_heading(now), sit=self.sit, dt=self.dt)
        self._send(self._upper(self.pack.default + offsets, now))
        yaw, v = self.yaw, self.cmd[:2] * (self.gain["vx"], self.gain["vy"])
        if np.hypot(*self.cmd[:2]) >= 0.1:
            self.xy += np.array([math.cos(yaw) * v[0] - math.sin(yaw) * v[1], math.sin(yaw) * v[0] + math.cos(yaw) * v[1]]) * self.dt

    # these two do the same as the playground's (soccat_rl/playground/sim.py)
    def _pick_side(self, mirrored: bool, now) -> bool:
        """Run the walker as its own mirror image? As trained it freezes when told to step left or to walk with its head
        turned right, and slides 6-12 cm when it waves its right arm; the other side of each is fine."""
        if self.fallen or self.sit or now - self.posture_t < 2.0:
            return False
        want = self.upper if now < self.upper_until else {}
        if not self.cmd.any():                                   # standing: the raised arm decides
            arm = want.get("right_shoulder_pitch", 0.0) - want.get("left_shoulder_pitch", 0.0)
            return arm > 0 if abs(arm) > 0.1 else mirrored
        if abs(self.cmd[1]) > 0.03 and abs(self.cmd[0]) < 0.05:
            return bool(self.cmd[1] > 0)
        yaw = want.get("neck_yaw", 0.0)
        return yaw < 0 if abs(yaw) > 0.1 else mirrored           # nothing one-sided asked for: no needless switching

    def _hold_heading(self, now) -> np.ndarray:
        """What the walker is told: the command, plus steering back to the held heading when that asks for no turn."""
        plain = self.action is None or self.action.kind == "command"
        if not (plain and self.cmd[:2].any() and self.cmd[2] == 0):
            self.hold = None if plain and not self.cmd.any() else [now, None, 0.0]
            return self.cmd
        if self.hold is None:                                    # from standing: the way it faces now
            self.hold = [now, self.yaw, 0.0]
        since, held, total = self.hold
        if held is None:                                         # straight after a turn
            if now - since < HOLD_SETTLE_S:
                return self.cmd
            held = self.yaw
        e = wrap(held - self.yaw)
        if abs(e) > HOLD_LET_GO:
            held, e, total = self.yaw, 0.0, 0.0
        total = float(np.clip(total + e * self.dt, -0.4, 0.4))
        self.hold = [since, held, total]
        return np.array([self.cmd[0], self.cmd[1], np.clip(HOLD_P * e + HOLD_I * total, -HOLD_MAX, HOLD_MAX)], np.float32)

    def _upper(self, target, now):
        """Gestures: the head and arms slew (4 rad/s) to the asked pose and back; the policy keeps the legs."""
        self.go_t = None if not self.cmd.any() else now if self.go_t is None else self.go_t
        active = bool(self.upper) and now < self.upper_until
        if not active and self.upper_now is None:
            return target
        goal = target[self.upper_idx].copy()
        if active:
            for n, v in self.upper.items():
                side = -1.0 if self.driving.mirrored else 1.0
                if n == "neck_yaw" and self.go_t is not None and side * v < -0.1:
                    # the trained walker freezes with its head turned right: straight to get going, then at most 17 deg
                    # (_pick_side avoids this by mirroring it, if the pack has the table and no sidestep needs the other side)
                    v = side * max(side * v, HEAD_RIGHT_MAX) if now - self.go_t > HEAD_START_S else 0.0
                goal[UPPER.index(n)] = v
        cur = target[self.upper_idx].copy() if self.upper_now is None else self.upper_now
        step = 4.0 * self.dt
        cur = cur + np.clip(goal - cur, -step, step)
        self.upper_now = cur
        if not active:
            self.upper = {}
            if np.abs(cur - goal).max() < 1e-3:
                self.upper_now = None
        out = target.copy()
        out[self.upper_idx] = cur
        return out

    def _send(self, target):
        if not np.all(np.isfinite(target)):
            self._limp("the policy produced an invalid number")
            return
        low, high = self.pack.low, self.pack.high
        if self.mode == "arming":           # a joint resting a little outside its range is eased back, not snapped
            low, high = np.minimum(low, self.start_pos), np.maximum(high, self.start_pos)
        self.target = np.clip(target, low, high)
        try:
            self.body.write(self.target)
        except BusError as e:
            self._limp(f"cannot write to the servos: {e}")

    def run(self, stop: threading.Event):
        nxt = time.monotonic()
        while not stop.is_set():
            t = time.monotonic()
            try:
                self.tick()
            except Exception as e:  # noqa: BLE001 - whatever breaks: let go rather than hold a wild pose
                with self.lock:
                    self._limp(f"internal error: {type(e).__name__}: {e}")
            t2 = time.monotonic()
            self.work_ms.append((t2 - t) * 1e3)
            self.ticks += 1
            nxt += self.dt
            if nxt < t2:
                self.late += 1
                nxt = t2
            else:
                time.sleep(nxt - t2)
