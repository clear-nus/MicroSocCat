"""JSON over HTTP, with the playground's names and shapes, so the same agent and scripts drive both.

It listens on the robot's loopback only: `soccat.py connect` forwards it over ssh, so whoever may log in may drive,
and nobody else on the network.
"""
from __future__ import annotations

import json
import math
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

import numpy as np

from .bus import BusError
from .control import Refused, Robot

NO_EYES = "the robot cannot see objects yet"


class Api:
    def __init__(self, robot: Robot, pack, reload=None):
        self.r, self.pack, self.reload = robot, pack, reload
        self.inbox, self.said = deque(maxlen=10), deque(maxlen=20)
        self.mic = {"mode": "off", "hold_until": 0.0, "status": "voice off (needs agent.py --voice)"}
        n = lambda b, k, d=0.0: self.num(b, k, d)  # noqa: E731
        r = robot
        self.routes = {
            "heartbeat": lambda b: {"mode": r.mode},
            "arm": lambda b: r.arm(),
            "disarm": lambda b: r.disarm(),
            "stop": lambda b: r.stop(),
            "command": lambda b: self.run(r.command(n(b, "vx"), n(b, "vy"), n(b, "wz"), n(b, "duration", 2.0)), b),
            "walk_to": lambda b: self.run(r.walk_to(
                n(b, "x"), n(b, "y"), math.radians(n(b, "heading_deg")) if b.get("heading_deg") is not None else None,
                b.get("frame", "world"), max(0.02, n(b, "tolerance", 0.05)), min(0.25, max(0.11, n(b, "speed", 0.2)))), b),
            "turn": lambda b: self.run(r.turn(math.radians(n(b, "heading_deg")), bool(b.get("relative"))), b),
            "look_around": lambda b: self.run(r.command(0, 0, 0.6, min(60.0, max(1.0, abs(n(b, "turns", 1.0)) * 13))), b),
            "sit": lambda b: self.run(r.set_sit(True), b),
            "stand_up": lambda b: self.run(r.set_sit(False), b),
            "wave": lambda b: self.run(r.wave(b.get("arm", "right")), b),
            "raise_hand": lambda b: self.run(r.raise_hand(b.get("arm", "right")), b),
            "look": self.look,
            "kick": lambda b: self.refuse(NO_EYES) if b.get("id") else self.run(r.kick(), b),
            "stairs_mode": self.stairs,
            "upper_pose": self.upper,
            "utter": self.utter,
            "inbox": lambda b: {"text": self.inbox.popleft() if self.inbox else None},
            "say": lambda b: self.say(str(b.get("text", ""))[:200]),
            "agent_note": lambda b: (r.log(f"agent: {str(b.get('text', ''))[:300]}"), {"ok": True})[1],
            "mic": self.set_mic,
            "reload": lambda b: self.reload(bool(b.get("give_up_bus"))),
            **{k: lambda b: self.refuse(NO_EYES) for k in ("go_to_object", "push_object", "climb", "chase_ball")},
            **{k: lambda b, k=k: self.refuse(f"{k} only exists in the simulator") for k in
               ("reset", "spawn", "remove", "clear", "move_object", "push", "lay_down", "steps", "table", "ledge_guard", "pusher")},
            "free_play": lambda b: self.refuse("free play is not offered on the real robot") if b.get("enabled", True) else {"free_play": False},
            "mimic": lambda b: self.refuse("copying a person is not offered on the real robot yet") if b.get("on", True) else {"on": False},
        }

    @staticmethod
    def num(b, k, d):
        v = float(b.get(k, d) or 0.0)
        if not math.isfinite(v):
            raise Refused(f"{k} is not a number")
        return v

    @staticmethod
    def refuse(why):
        raise Refused(why)

    def run(self, a, b):
        a.dont_stop = bool(b.get("dont_stop"))
        if b.get("wait"):
            a.done.wait(min(600.0, float(b.get("timeout", 60))))
        with self.r.lock:
            out = {"behaviour": a.info(self.r.clock())}
            if b.get("wait"):
                out.update(robot=self.state()["robot"], objects=[])
            return out

    def stairs(self, b):
        if "stairs" not in self.pack.policies:
            raise Refused("this pack has no stairs model")
        self.r.stairs_mode = bool(b.get("enabled", True))
        return {"stairs_mode": self.r.stairs_mode}

    def upper(self, b):
        self.r.set_upper(b.get("pose") or {}, 1.0)
        return {"ok": True}

    def look(self, b):
        yaw, pitch, s = self.num(b, "yaw_deg", 0), self.num(b, "pitch_deg", 0), self.num(b, "seconds", 5)
        self.r.look(math.radians(yaw), math.radians(pitch), s)
        return {"look": {"neck_yaw": yaw, "head_pitch": pitch}, "seconds": s}

    def utter(self, b):
        text = str(b.get("text", "")).strip()[:300]
        if text.lower().strip(" .!") in ("stop", "halt", "freeze", "whoa"):      # do not wait for a language model
            self.r.stop()
        if text:
            self.inbox.append(text)
            self.r.log(f'heard: "{text}"')
        return {"heard": text}

    def say(self, text):
        self.said.append(text)
        self.r.log(f'robot says: "{text}"')
        return {"said": text}

    def set_mic(self, b):
        if b.get("mode") in ("off", "listen", "hold"):
            self.mic["mode"] = b["mode"]
        if "hold" in b:
            self.mic["hold_until"] = time.time() + 0.35 if b["hold"] else 0.0
        if "status" in b:
            self.mic["status"] = str(b["status"])[:200]
        return self.mic_state()

    def mic_state(self):
        return {"mode": self.mic["mode"], "holding": time.time() < self.mic["hold_until"], "status": self.mic["status"]}

    def state(self) -> dict:
        r = self.r
        with r.lock:
            s, h, now = r.sensors, r.body.health, r.clock()
            a = r.action or r.last_action_info
            work = sorted(r.work_ms) or [0.0]
            c = -float(s.gravity[2]) if s else 1.0
            return {
                "real": True, "time_s": round(now - r.t_start, 2), "mode": r.mode,
                "limp_because": r.why_limp if r.mode == "limp" else None, "stops": r.stops,
                "robot": {"position": [round(float(v), 3) for v in r.xy] + [0.0], "position_is": "estimated from the asked speed",
                          "yaw_deg": round(math.degrees(r.yaw), 1), "fallen": r.fallen, "posture": r.posture(),
                          "getting_up": {"for_s": round(now - r.fallen_t, 1)} if r.fallen else None,
                          "tilt_deg": round(math.degrees(math.acos(min(1.0, max(-1.0, c)))), 1)},
                "command": dict(zip(("vx", "vy", "wz"), (round(float(v), 3) for v in r.cmd))),
                "behaviour": a.info(now) if a else None,
                "driving": next(k for k, p in self.pack.policies.items() if p is r.driving),
                "pack": self.pack.info(), "stairs_mode": r.stairs_mode,
                "health": {"volts": round(h.volts, 2), "max_temp_c": max(h.temps, default=0),
                           "servo_errors": {str(k): v for k, v in h.errors.items()}, "failed_reads": r.total_fails,
                           "link_age_s": round(min(999.0, now - r.contact), 2),
                           "tick_ms": {"median": round(work[len(work) // 2], 2), "max": round(work[-1], 2)},
                           "late_ticks": r.late, "ticks": r.ticks},
                "objects": [], "camera": None, "steps": None, "perception": "none", "free_play": False, "person_looking_s": 0.0,
                "said": list(self.said)[-3:],
                "recent_events": [f"t={t}: {e}" for t, e in list(r.events)[-8:]],
            }

    def joints(self) -> dict:
        r = self.r
        with r.lock:
            if r.sensors is None:
                raise Refused(r.why_limp)
            return {n: {"servo": i, "pos": round(float(p), 4), "target": round(float(t), 4), "default": round(float(d), 4)}
                    for n, i, p, t, d in zip(self.pack.joints, self.pack.servo_ids, r.sensors.pos, r.target, self.pack.default)}


PAGE = (Path(__file__).parent / "page.html").read_bytes()
LOCAL = ("127.0.0.1", "localhost", "[::1]")


def _handler(api: Api):
    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        timeout = 30

        def log_message(self, *a):
            pass

        def send(self, code, body, ctype="application/json"):
            data = body if isinstance(body, bytes) else json.dumps(body, default=lambda x: x.item() if isinstance(x, np.generic) else str(x)).encode()
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def ours(self) -> bool:
            """Not a web page elsewhere that makes the user's browser talk to the robot."""
            host = (self.headers.get("Host") or "").rsplit(":", 1)[0]
            origin = self.headers.get("Origin")
            if host in LOCAL and (origin is None or urlparse(origin).netloc == self.headers.get("Host")):
                return True
            self.close_connection = True
            self.send(403, {"error": "only for programs on this computer"})
            return False

        def answer(self, f):
            try:
                self.send(200, f())
            except (Refused, BusError) as e:
                self.send(400, {"error": str(e)})
            except (KeyError, TypeError, ValueError) as e:
                self.send(400, {"error": f"bad request: {type(e).__name__}: {e}"})

        def do_GET(self):
            if not self.ours():
                return
            p = urlparse(self.path).path
            if p == "/":
                return self.send(200, PAGE, "text/html; charset=utf-8")
            f = {"/state": api.state, "/joints": api.joints, "/mic": api.mic_state, "/mimic": lambda: {"on": False},
                 "/policies": lambda: {"current": api.pack.name, "pack": api.pack.info()}}.get(p)
            if f is None:
                return self.send(404, {"error": f"no route GET {p}"})
            self.answer(f)

        def do_POST(self):
            if not self.ours():
                return
            n = int(self.headers.get("Content-Length") or 0)
            if n > 65536:
                self.close_connection = True
                return self.send(413, {"error": "too large"})
            raw = self.rfile.read(n)
            name = urlparse(self.path).path.strip("/")
            if name not in api.routes:
                return self.send(404, {"error": f"no route POST /{name}"})
            api.r.touch()

            def go():
                body = json.loads(raw or b"{}")
                if not isinstance(body, dict):
                    raise ValueError("the body must be a JSON object")
                return api.routes[name](body)
            self.answer(go)
    return H


def serve(api: Api, host="127.0.0.1", port=8765) -> ThreadingHTTPServer:
    srv = ThreadingHTTPServer((host, port), _handler(api))
    srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv
