"""A simulated SoCCat at the end of a virtual serial line: 16 servos and the IMU board answer the real bus protocol, with
MuJoCo and the trained motor model behind them. The robot's program runs against it unchanged, drivers included.

    uv run --project soccat_rl python runtime/sim_robot.py --pack PACK --home /tmp/simbot [--view]

Servo directions, zero offsets and the IMU's mounting are scrambled on purpose; the matching robot.yaml goes to --home.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import pty
import select
import sys
import time
import tty
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RL = Path(os.environ.get("SOCCAT_RL", HERE.parent / "soccat_rl"))
sys.path[:0] = [str(HERE), str(RL / "scripts"), str(RL / "src")]
from soccat_runtime import config  # noqa: E402
from soccat_runtime.bus import IMU_ID, Dxl2, ImuDecoder, Sts, TICK  # noqa: E402

PHYS_DT, SUBSTEPS = 0.005, 2


class Servo:
    """Register memory of one servo."""

    def __init__(self, sid, kind):
        self.id, self.mem = sid, bytearray(256)
        if kind == "xl330":
            self.mem[0:2], self.mem[9], self.mem[11], self.mem[63] = b"\xb0\x04", 250, 3, 53
            self.mem[80:82], self.mem[84:86] = b"\x00\x00", b"\x90\x01"
        else:
            self.mem[3:5], self.mem[21], self.mem[22], self.mem[33] = b"\x09\x03", 32, 40, 4


class SimRobot:
    def __init__(self, meta: dict, kind="xl330", seed=0, scramble=True, vin=7.4, motor=None, imu=None):
        import infer_policy as ip
        import mujoco
        from mjlab_microduck.robot.specs import get_spec
        self.mj, self.kind, spec = mujoco, kind, get_spec("soccat", meta["robot"]["version"])
        self.motor, self.imu_protocol = motor, imu or ("dxl" if kind == "xl330" else "feetech")
        bam = ip.load_bam_model(spec.kp_fw, vin, ip.BAM_MAX_CURRENT)
        if motor:                           # HD-1910 physics: soccat_rl's playground/servos.py
            sys.path.insert(0, str(Path(ip.__file__).resolve().parents[1] / "playground"))
            import servos
            bam = servos.load(motor, vin, 8, like=bam)
        self.model, self.data, self.bam, _ = ip.load_mujoco_with_bam(
            str(spec.scene_xml), bam, PHYS_DT / SUBSTEPS, 0.1, min(ip.BAM_VIN_MIN, vin - 1), per_joint_motors=())
        m, d = self.model, self.data
        m.geom_solref[:] = (0.006, 1.0)
        m.geom_solimp[:, :3] = (0.95, 0.99, 0.001)
        key = m.key("STAND")
        mujoco.mj_resetDataKeyframe(m, d, key.id)
        mujoco.mj_forward(m, d)
        self.bam.reset(d.qpos)
        J = meta["robot"]["joints"]
        self.ids = [j["servo"] for j in J]
        self.qadr = [int(m.joint(j["name"]).qposadr[0]) for j in J]
        self.dadr = [int(m.joint(j["name"]).dofadr[0]) for j in J]
        self.ctrl_of = [[m.joint(int(m.actuator_trnid[i, 0])).name for i in range(m.nu)].index(j["name"]) for j in J]
        self.trunk, self.gyro = m.body("trunk_base").id, int(m.sensor_adr[m.sensor("imu_ang_vel").id])
        rng = np.random.default_rng(seed)
        n = len(self.ids)
        self.sign = rng.choice([-1, 1], n) if scramble else np.ones(n)
        self.zero = rng.uniform(-0.15, 0.15, n) if scramble else np.zeros(n)
        self.mount = np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]], float) if scramble else np.eye(3)     # Microduck's way round
        # one whole-millisecond command delay, the trained 15-30 ms minus what the real loop itself adds
        self.delay = ip.BamCommandDelay(ip.BAM_DELAY_MIN_LAG * SUBSTEPS, ip.BAM_DELAY_MAX_LAG * SUBSTEPS, seed=seed)
        self.delay.reset(d.qpos[[self.qadr[self.ctrl_of.index(c)] for c in range(n)]])
        self.servos = {i: Servo(i, kind) for i in self.ids}
        self.dead: set[int] = set()         # ids that stop answering (tests)
        self.volts, self.temp, self.shove, self.imu_status = vin, 35, None, 0
        self.hold = None                    # trunk held in the air at this qpos (tests, calibration)
        self.master, slave = pty.openpty()
        tty.setraw(self.master)
        tty.setraw(slave)
        os.set_blocking(self.master, False)
        self.port = os.ttyname(slave)
        os.close(slave)                     # so a crashed program's lock on the line goes with it
        self.buf, self.lost, self.writes = bytearray(), 0.0, 0
        self.rng = rng

    def calibration(self) -> dict:
        c = {k: (dict(v) if isinstance(v, dict) else v) for k, v in config.DEFAULT.items()}
        c["servo"].update(kind=self.kind, port=self.port, bus_volts=self.volts if self.volts < 7 else None)
        c["imu"] = dict(c["imu"], protocol=self.imu_protocol)
        c.update(calibrated=True, directions={i: int(s) for i, s in zip(self.ids, self.sign)},
                 zero_offsets={i: round(float(z), 5) for i, z in zip(self.ids, self.zero)}, imu_mount=self.mount.tolist())
        return c

    # -- registers <- physics
    def _refresh(self):
        d = self.data
        ticks = np.round(self.sign * (d.qpos[self.qadr] + self.zero) / TICK + 2048).astype(int)
        vel = self.sign * d.qvel[self.dadr]
        for i, t, v in zip(self.ids, ticks, vel):
            mem = self.servos[i].mem
            if self.kind == "xl330":
                mem[128:132] = int(round(v / (0.229 * 2 * math.pi / 60))).to_bytes(4, "little", signed=True)
                mem[132:136] = int(t).to_bytes(4, "little", signed=True)
                mem[144:146], mem[146] = int(self.volts * 10).to_bytes(2, "little"), self.temp
            else:
                s = int(round(v / TICK))
                mem[56:58] = int(t).to_bytes(2, "little")
                mem[58:60] = (abs(s) | (0x8000 if s < 0 else 0)).to_bytes(2, "little")
                mem[62], mem[63] = int(self.volts * 10), self.temp

    def _imu(self) -> bytes:
        d = self.data
        g = self.mount.T @ d.sensordata[self.gyro:self.gyro + 3] + self.rng.normal(0, 0.005, 3)
        R = d.xmat[self.trunk].reshape(3, 3) @ self.mount
        q = np.zeros(4)
        self.mj.mju_mat2Quat(q, R.ravel())
        q = q if q[0] >= 0 else -q
        raw = np.clip(np.round(g / ImuDecoder.GYRO), -32768, 32767).astype("<i2")
        self.imu_count = (getattr(self, "imu_count", 0) + 1) % 256
        return raw.tobytes() + q[1:].astype("<f2").tobytes() + bytes([self.imu_count, self.imu_status, 0])

    # -- bus
    def _answer(self, proto, sid, data=b""):
        if proto is Dxl2:
            return Dxl2.packet(sid, 0x55, b"\x00" + data)
        return Sts.packet(sid, 0, data)

    def _serve(self):
        try:
            self.buf += os.read(self.master, 4096)
        except BlockingIOError:
            return
        except OSError:                     # nobody has the line open
            self.buf.clear()
            time.sleep(0.001)
            return
        while True:
            # an IMU board in Dynamixel mode on a Feetech bus: both kinds of packet share the line
            dx = self.buf.find(Dxl2.HEAD)
            proto = Dxl2 if dx == 0 or (self.kind == "xl330") else Sts
            p = proto.parse(self.buf)
            if p is None:
                return
            sid, inst, prm = p
            two = proto is Dxl2
            head = (lambda b: (int.from_bytes(b[:2], "little"), int.from_bytes(b[2:4], "little"), b[4:])) if two else (lambda b: (b[0], b[1], b[2:]))
            out = b""
            self._refresh()
            if inst == 0x82:
                addr, size, ids = head(prm)
                for i in ids:
                    if i in self.dead:
                        break                                    # the ones after it wait in vain, as on the real bus
                    out += self._answer(proto, i, self._imu()[:size] if i == IMU_ID else bytes(self.servos[i].mem[addr:addr + size]))
            elif inst == 0x83:
                addr, size, rest = head(prm)
                self.writes += 1
                for k in range(0, len(rest), size + 1):
                    if rest[k] in self.servos and rest[k] not in self.dead:
                        self.servos[rest[k]].mem[addr:addr + size] = rest[k + 1:k + 1 + size]
            elif sid == IMU_ID and two == (self.imu_protocol == "dxl") and inst == 2 and IMU_ID not in self.dead:
                addr, size, _ = head(prm)
                if addr == (124 if two else 56):
                    out = self._answer(proto, sid, self._imu()[:size])
            elif sid in self.servos and sid not in self.dead:
                mem = self.servos[sid].mem
                if inst == 2:
                    addr, size, _ = head(prm)
                    out = self._answer(proto, sid, bytes(mem[addr:addr + size]))
                elif inst == 3:
                    addr, data = (int.from_bytes(prm[:2], "little"), prm[2:]) if two else (prm[0], prm[1:])
                    permanent = addr < 64 if self.kind == "xl330" else False
                    if not (permanent and mem[64]):
                        mem[addr:addr + len(data)] = data
                    out = self._answer(proto, sid)
            if out and self.rng.random() >= self.lost:
                time.sleep(len(out) * 1e-5)                      # 1 Mbit/s
                try:
                    os.write(self.master, out)
                except OSError:
                    pass

    # -- physics
    def step(self):
        d = self.data
        goal, on = (116, 64) if self.kind == "xl330" else (42, 40)
        size = 4 if self.kind == "xl330" else 2
        tgt = self.delay.command.copy()
        for k, i in enumerate(self.ids):
            mem = self.servos[i].mem
            if mem[on]:
                tgt[self.ctrl_of[k]] = self.sign[k] * (int.from_bytes(mem[goal:goal + size], "little") - 2048) * TICK - self.zero[k]
            else:
                tgt[self.ctrl_of[k]] = d.qpos[self.qadr[k]]
        self.delay.command = tgt
        if self.motor:                      # the physics obeys the P register, as a servo does
            self.bam.model.actuator.kp = float(self.servos[self.ids[0]].mem[21])
        if self.shove:
            d.xfrc_applied[self.trunk, :3] = self.shove[0]
            self.shove = (self.shove[0], self.shove[1] - PHYS_DT) if self.shove[1] > PHYS_DT else None
        else:
            d.xfrc_applied[self.trunk, :3] = 0
        for _ in range(SUBSTEPS):
            self.delay.apply(self.bam)
            self.bam.update()
            self.mj.mj_step(self.model, d)
            if self.hold is not None:
                d.qpos[:7], d.qvel[:6] = self.hold, 0

    def run(self, stop=lambda: False, each=None, control: Path | None = None):
        nxt = time.monotonic()
        k = 0
        while not stop():
            left = nxt - time.monotonic()
            if left > 0:
                if select.select([self.master], [], [], left)[0]:
                    self._serve()
                continue
            nxt = max(nxt + PHYS_DT, time.monotonic() - 0.05)
            self.step()
            k += 1
            if each and k % 4 == 0:
                each()
            if control and k % 10 == 0:
                self._control(control)

    def truth(self) -> dict:
        R, p = self.data.xmat[self.trunk].reshape(3, 3), self.data.xpos[self.trunk]
        return {"t": round(float(self.data.time), 2), "x": round(float(p[0]), 3), "y": round(float(p[1]), 3), "z": round(float(p[2]), 3),
                "yaw_deg": round(math.degrees(math.atan2(R[1, 0], R[0, 0])), 1), "up": round(float(R[2, 2]), 3)}

    def _control(self, d: Path):
        """Tests and demos: truth.json is written; a line of JSON in do.json is carried out (shove, dead, volts, temp, lost)."""
        do = d / "do.json"
        if do.exists():
            for k, v in json.loads(do.read_text()).items():
                setattr(self, k, (np.array(v[0], float), v[1]) if k == "shove" else set(v) if k == "dead" else v)
            do.unlink()
        tmp = d / "truth.tmp"
        tmp.write_text(json.dumps(self.truth()))
        tmp.replace(d / "truth.json")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pack", type=Path, required=True)
    ap.add_argument("--home", type=Path, required=True, help="folder that gets robot.yaml")
    ap.add_argument("--kind", choices=("xl330", "hd1910"), default="xl330")
    ap.add_argument("--volts", type=float, default=7.4, help="servo supply, e.g. 6 behind a converter")
    ap.add_argument("--motor", choices=("hd1910-feetech", "hd1910-luwu"), help="HD-1910 motor physics (default: XL330's)")
    ap.add_argument("--imu", choices=("dxl", "feetech"), help="protocol of the IMU board (default: the servos')")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--view", action="store_true", help="show it in MuJoCo's window")
    a = ap.parse_args()
    sim = SimRobot(json.loads((a.pack / "pack.json").read_text()), a.kind, a.seed, vin=a.volts, motor=a.motor, imu=a.imu)
    a.home.mkdir(parents=True, exist_ok=True)
    config.save(a.home / "robot.yaml", sim.calibration())
    print(f"simulated robot on {sim.port}; calibration in {a.home / 'robot.yaml'}", flush=True)
    if a.view:
        import mujoco.viewer
        with mujoco.viewer.launch_passive(sim.model, sim.data) as v:
            sim.run(lambda: not v.is_running(), v.sync, a.home)
    else:
        sim.run(control=a.home)


if __name__ == "__main__":
    main()
