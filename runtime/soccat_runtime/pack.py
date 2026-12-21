"""A policy pack: one folder with pack.json and the ONNX files it names. Everything the robot needs to run the
policies is in it (joints, servo ids, default pose, gains, what each input is), so changing the model never means
changing code on the robot.

Each policy also carries a few recorded inputs with the outputs they gave on the laptop. `Pack.check()` replays them:
the robot refuses a file that was damaged or that its onnxruntime computes differently.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np

FORMAT = 1
# input blocks the runtime knows how to fill -> width (None: one per joint). Anything else in a policy is refused.
BLOCKS = {"base_ang_vel": 3, "projected_gravity": 3, "joint_pos": None, "joint_vel": None, "actions": None,
          "twist": 3, "head_pose": None, "body_pose": None, "arm_pose": None, "posture": None, "gait_clock": 2}
CHECK_TOL = 2e-3   # rad


class PackError(Exception):
    pass


class Policy:
    """One ONNX policy. act() returns joint offsets from the default pose, policy joint order."""

    def __init__(self, path: Path, spec: dict, n_joints: int):
        import onnxruntime as ort
        self.path, self.spec, self.n = path, spec, n_joints
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != spec["sha256"]:
            raise PackError(f"{path.name}: checksum does not match pack.json (damaged or swapped file)")
        opt = ort.SessionOptions()
        opt.intra_op_num_threads = opt.inter_op_num_threads = 1     # a small network: threads only add jitter
        opt.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        self.sess = ort.InferenceSession(data, opt, providers=["CPUExecutionProvider"])
        self.inp = self.sess.get_inputs()[0].name
        width, start = int(self.sess.get_inputs()[0].shape[-1]), 0
        self.at: dict[str, slice] = {}
        for name, size in spec["obs"]:
            if name not in BLOCKS:
                raise PackError(f"{path.name}: this runtime does not know the input block {name!r}: update the runtime")
            want = BLOCKS[name] or (n_joints if name in ("joint_pos", "joint_vel", "actions") else size)
            if size != want:
                raise PackError(f"{path.name}: input block {name} is {size} wide, expected {want}")
            self.at[name] = slice(start, start + size)
            start += size
        if start != width:
            raise PackError(f"{path.name}: pack.json describes {start} inputs, the network has {width}")
        out = int(self.sess.get_outputs()[0].shape[-1])
        if out != n_joints:
            raise PackError(f"{path.name}: {out} outputs for {n_joints} joints")
        self.width, self.sit_index = width, spec.get("sit_index")
        self.gets_up = bool(spec.get("gets_up_unasked"))
        self.period = spec.get("gait_period_s")
        if "gait_clock" in self.at and not self.period:
            raise PackError(f"{path.name}: it has a gait clock but pack.json gives no gait_period_s")
        self.limits = {k: tuple(v) for k, v in spec["limits"].items()}
        self.mirror = None      # tables to run it as its own mirror image, for a model that is better on one side
        if m := spec.get("mirror"):
            for order, sign, size in ((m["obs"], m["obs_sign"], width), (m["joints"], m["joint_sign"], n_joints)):
                if sorted(order) != list(range(size)) or len(sign) != size or any(abs(s) != 1 for s in sign):
                    raise PackError(f"{path.name}: the mirror table in pack.json does not fit the network")
            self.mirror = (np.array(m["obs"]), np.array(m["obs_sign"], np.float32),
                           np.array(m["joints"]), np.array(m["joint_sign"], np.float32))
        self.reset()

    def reset(self):
        self.last_action, self.phase, self.mirrored = np.zeros(self.n, np.float32), 0.0, False

    def take_over(self, other: "Policy"):
        """Continue mid-stride where `other` left off."""
        self.last_action, self.phase, self.mirrored = other.last_action.copy(), other.phase, False

    def act(self, gyro, gravity, joint_pos, joint_vel, twist, sit=False, dt=0.02) -> np.ndarray:
        x = np.zeros((1, self.width), np.float32)
        for name, v in (("base_ang_vel", gyro), ("projected_gravity", gravity), ("joint_pos", joint_pos),
                        ("joint_vel", joint_vel), ("actions", self.last_action), ("twist", twist)):
            x[0, self.at[name]] = v
        if "gait_clock" in self.at:
            a = 2 * np.pi * self.phase
            x[0, self.at["gait_clock"]] = np.sin(a), np.cos(a)
            self.phase = (self.phase + dt / self.period) % 1.0
        if self.sit_index is not None:
            x[0, self.sit_index] = float(sit)
        if self.mirrored and self.mirror is not None:
            order, sign, joints, joint_sign = self.mirror
            self.last_action = self.run(x[:, order] * sign)[joints] * joint_sign    # the robot's own left and right
        else:
            self.last_action = self.run(x)
        return self.last_action

    def run(self, x: np.ndarray) -> np.ndarray:
        return self.sess.run(None, {self.inp: x})[0][0].astype(np.float32)

    def check(self) -> dict:
        c = self.spec["check"]
        x, want = np.array(c["inputs"], np.float32), np.array(c["outputs"], np.float32)
        err = max(float(np.abs(self.run(xi[None]) - w).max()) for xi, w in zip(x, want))
        if not err <= CHECK_TOL:
            raise PackError(f"{self.path.name}: outputs differ from the laptop's by up to {err:.4f} rad")
        ms = []
        for _ in range(200):
            t = time.perf_counter()
            self.run(x[:1])
            ms.append((time.perf_counter() - t) * 1e3)
        return {"max_error_rad": round(err, 6), "median_ms": round(float(np.median(ms)), 3),
                "p99_ms": round(float(np.percentile(ms, 99)), 3)}


class Pack:
    def __init__(self, directory: str | Path):
        self.dir = Path(directory)
        try:
            self.meta = m = json.loads((self.dir / "pack.json").read_text())
        except FileNotFoundError:
            raise PackError(f"no pack.json in {self.dir}") from None
        if m.get("format") != FORMAT:
            raise PackError(f"pack format {m.get('format')}, this runtime reads {FORMAT}: update the runtime")
        self.name, self.version = m["name"], m["version"]
        j = m["robot"]["joints"]
        self.joints = [x["name"] for x in j]
        self.servo_ids = [int(x["servo"]) for x in j]
        self.default = np.array([x["default"] for x in j], np.float32)
        self.low, self.high = (np.array([x[k] for x in j], np.float32) for k in ("min", "max"))
        if len(set(self.servo_ids)) != len(j):
            raise PackError("two joints share a servo id")
        self.hz, self.kp = int(m["robot"]["control_hz"]), float(m["robot"]["xl330_p_gain"])
        self.policies = {}
        for role, f in m["roles"].items():
            if Path(f).name != f:
                raise PackError(f"{role}: file names only, not paths: {f!r}")
            self.policies[role] = Policy(self.dir / f, m["policies"][f], len(j))
        if "main" not in self.policies:
            raise PackError("the pack has no main policy")

    def check(self) -> dict:
        return {role: p.check() for role, p in self.policies.items()}

    def info(self) -> dict:
        return {"name": self.name, "version": self.version, "robot_model": self.meta["robot"]["version"],
                "roles": self.meta["roles"]}
