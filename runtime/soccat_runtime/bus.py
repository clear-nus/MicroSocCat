"""The servo bus: 16 servos and the IMU board on one 1 Mbit/s serial line.

Two servo protocols: Dynamixel 2.0 (XL330) and Feetech STS (HD-1910). The IMU board (an LSM6DSV16X behind a small
controller, as in Microduck) is id 200 and speaks either protocol. Register numbers: ROBOTIS' XL330 e-manual,
Feetech's STS memory table; the IMU block and the startup settings follow Pollen's microduck (Apache-2.0).
"""
from __future__ import annotations

import fcntl
import math
import os
import select
import struct
import termios
import time
from dataclasses import dataclass, field

import numpy as np

IMU_ID = 200
TICK = 2 * math.pi / 4096


class BusError(Exception):
    pass


@dataclass
class Sensors:
    pos: np.ndarray                 # joint angles, rad, policy order
    vel: np.ndarray                 # rad/s
    gyro: np.ndarray                # trunk frame, rad/s
    gravity: np.ndarray             # unit vector in the trunk frame; upright = (0, 0, -1)
    yaw: float                      # heading, rad, from an arbitrary start


@dataclass
class Health:
    volts: float = 0.0
    temps: list = field(default_factory=list)      # deg C, policy order
    errors: dict = field(default_factory=dict)     # servo id -> hardware error byte


class Port:
    """A raw serial line (or a pty). Standard library only."""

    def __init__(self, path: str, baud: int = 1_000_000):
        try:
            self.fd = os.open(path, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
        except OSError as e:
            raise BusError(f"cannot open {path}: {e.strerror}. Is the serial port enabled, and are you in the "
                           "dialout group?") from None
        try:
            fcntl.ioctl(self.fd, termios.TIOCEXCL)      # two programs on one bus corrupt each other
            speed = getattr(termios, f"B{baud}")
            a = termios.tcgetattr(self.fd)
            a[0] = a[1] = a[3] = 0
            a[2] = termios.CS8 | termios.CREAD | termios.CLOCAL
            a[4] = a[5] = speed
            a[6][termios.VMIN] = a[6][termios.VTIME] = 0
            termios.tcsetattr(self.fd, termios.TCSANOW, a)
        except (OSError, termios.error) as e:
            os.close(self.fd)
            raise BusError(f"cannot set up {path}: {e}") from None

    def flush(self):
        termios.tcflush(self.fd, termios.TCIFLUSH)

    def write(self, data: bytes):
        end = time.monotonic() + 0.05
        while data:
            try:
                data = data[os.write(self.fd, data):]
            except BlockingIOError:
                if not select.select([], [self.fd], [], max(0, end - time.monotonic()))[1]:
                    raise BusError("serial port does not take data") from None
            except OSError as e:
                raise BusError(f"serial port gone: {e.strerror}") from None

    def read(self, timeout: float) -> bytes:
        try:
            if select.select([self.fd], [], [], max(0.0, timeout))[0]:
                return os.read(self.fd, 4096)
        except BlockingIOError:
            pass
        except OSError as e:
            raise BusError(f"serial port gone: {e.strerror}") from None
        return b""

    def close(self):
        try:
            fcntl.ioctl(self.fd, termios.TIOCNXCL)
        except OSError:
            pass
        os.close(self.fd)


# -- packets ---------------------------------------------------------------------------------------

def _crc_table():
    t = []
    for i in range(256):
        c = i << 8
        for _ in range(8):
            c = ((c << 1) ^ 0x8005 if c & 0x8000 else c << 1) & 0xFFFF
        t.append(c)
    return t


_CRC = _crc_table()


def crc16(data: bytes) -> int:
    c = 0
    for b in data:
        c = ((c << 8) & 0xFFFF) ^ _CRC[(c >> 8) ^ b]
    return c


class Dxl2:
    """Dynamixel protocol 2.0."""
    HEAD = b"\xff\xff\xfd\x00"

    @classmethod
    def packet(cls, sid: int, inst: int, params: bytes = b"") -> bytes:
        body = (bytes([inst]) + params).replace(b"\xff\xff\xfd", b"\xff\xff\xfd\xfd")
        p = cls.HEAD + bytes([sid]) + struct.pack("<H", len(body) + 2) + body
        return p + struct.pack("<H", crc16(p))

    @classmethod
    def parse(cls, buf: bytearray):
        """Take the next good packet out of buf -> (id, instruction, params) or None if more bytes are needed."""
        while True:
            i = buf.find(cls.HEAD)
            if i < 0:
                del buf[:max(0, len(buf) - 3)]
                return None
            del buf[:i]
            if len(buf) < 7:
                return None
            n = struct.unpack_from("<H", buf, 5)[0]
            if n < 3 or n > 600:
                del buf[:4]
                continue
            if len(buf) < 7 + n:
                return None
            p = bytes(buf[:7 + n])
            if crc16(p[:-2]) != struct.unpack("<H", p[-2:])[0]:
                del buf[:4]
                continue
            del buf[:7 + n]
            body = p[7:-2].replace(b"\xff\xff\xfd\xfd", b"\xff\xff\xfd")
            return p[4], body[0], body[1:]

    @staticmethod
    def status(inst: int, params: bytes):
        return (params[0] & 0x7F, params[1:]) if inst == 0x55 and params else None

    @classmethod
    def sync_read(cls, ids, addr, size):
        return cls.packet(0xFE, 0x82, struct.pack("<HH", addr, size) + bytes(ids))

    @classmethod
    def sync_write(cls, addr, size, items):
        return cls.packet(0xFE, 0x83, struct.pack("<HH", addr, size) + b"".join(bytes([i]) + d for i, d in items))

    @classmethod
    def read(cls, sid, addr, size):
        return cls.packet(sid, 0x02, struct.pack("<HH", addr, size))

    @classmethod
    def write(cls, sid, addr, data):
        return cls.packet(sid, 0x03, struct.pack("<H", addr) + data)


class Sts:
    """Feetech's STS protocol."""
    HEAD = b"\xff\xff"

    @classmethod
    def packet(cls, sid: int, inst: int, params: bytes = b"") -> bytes:
        p = bytes([sid, len(params) + 2, inst]) + params
        return cls.HEAD + p + bytes([~sum(p) & 0xFF])

    @classmethod
    def parse(cls, buf: bytearray):
        while True:
            i = buf.find(cls.HEAD)
            if i < 0:
                del buf[:max(0, len(buf) - 1)]
                return None
            del buf[:i]
            if len(buf) < 4:
                return None
            if buf[2] == 0xFF or buf[3] < 2:
                del buf[:1]
                continue
            n = 4 + buf[3]
            if len(buf) < n:
                return None
            p = bytes(buf[:n])
            if ~sum(p[2:-1]) & 0xFF != p[-1]:
                del buf[:2]
                continue
            del buf[:n]
            return p[2], p[4], p[5:-1]

    @staticmethod
    def status(inst: int, params: bytes):
        return inst, params                       # the byte after the length is the error byte in an answer

    @classmethod
    def sync_read(cls, ids, addr, size):
        return cls.packet(0xFE, 0x82, bytes([addr, size]) + bytes(ids))

    @classmethod
    def sync_write(cls, addr, size, items):
        return cls.packet(0xFE, 0x83, bytes([addr, size]) + b"".join(bytes([i]) + d for i, d in items))

    @classmethod
    def read(cls, sid, addr, size):
        return cls.packet(sid, 0x02, bytes([addr, size]))

    @classmethod
    def write(cls, sid, addr, data):
        return cls.packet(sid, 0x03, bytes([addr]) + data)


# -- IMU ---------------------------------------------------------------------------------------------

def quat_mul(a, b):
    w, x, y, z = a
    W, X, Y, Z = b
    return np.array([w * W - x * X - y * Y - z * Z, w * X + x * W + y * Z - z * Y,
                     w * Y - x * Z + y * W + z * X, w * Z + x * Y - y * X + z * W])


def quat_mat(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


class ImuDecoder:
    """12-byte block: gyro xyz (int16, 17.5 mdps) and orientation quaternion xyz (half floats, w = the rest)."""
    GYRO = math.radians(0.0175)

    def __init__(self, mount, gyro_dps=0.0175):
        self.unit = math.radians(gyro_dps)
        self.mount = np.asarray(mount, float)        # 3x3, sensor -> trunk
        self.R, self.samples, self.repeats, self.last = None, 0, 0, b""

    def decode(self, block: bytes):
        """-> gyro, gravity, yaw in the trunk frame. Raises while there is no orientation, or when it is frozen."""
        self.repeats = self.repeats + 1 if block == self.last else 0
        self.last = block
        if self.repeats >= 25:
            raise BusError("the IMU keeps sending the same sample (frozen)")
        gyro = self.mount @ (np.frombuffer(block[:6], "<i2") * self.unit)
        if any(block[6:12]):
            v = np.frombuffer(block[6:12], "<f2").astype(float)
            n = float(v @ v)
            if math.isfinite(n) and n <= 1.02:
                self.R = quat_mat(np.concatenate([[math.sqrt(max(0.0, 1 - n))], v / max(1.0, math.sqrt(n))])) @ self.mount.T
                self.samples += 1
        if self.R is None:
            raise BusError("the IMU has no orientation yet")
        return gyro, -self.R[2], math.atan2(self.R[1, 0], self.R[0, 0])


# -- the robot -----------------------------------------------------------------------------------------

KINDS = ("xl330", "hd1910")


class Body:
    """Servos and IMU as joint angles in policy order. cal: see config.py."""

    def __init__(self, port: str, kind: str, ids, kp: float, cal: dict, imu: bool = True, timeout: float = 0.012):
        if kind not in KINDS:
            raise BusError(f"unknown servo kind {kind!r}: use one of {', '.join(KINDS)}")
        self.kind, self.ids, self.kp, self.timeout, self.has_imu = kind, list(ids), kp, timeout, imu
        self.proto = Dxl2 if kind == "xl330" else Sts
        self.sign = np.array([cal["directions"].get(i, 1) for i in self.ids], float)
        self.zero = np.array([cal["zero_offsets"].get(i, 0.0) for i in self.ids], float)
        self.speed_unit = float(cal.get("hd1910_speed_steps", 1)) * TICK     # steps/s per count: 1 or 50
        self.gain_d = int(cal.get("d_gain", 0))
        self.imu = ImuDecoder(cal["imu_mount"], cal.get("gyro_dps", 0.0175))
        # where the IMU board keeps its block: 124 in Dynamixel's protocol, 56 (15 bytes: + counter, status, 0) in Feetech's
        self.imu_at = (Sts, 56, 15) if cal.get("imu_protocol", "dxl") == "feetech" else (Dxl2, 124, 12)
        self.port, self.buf, self.health = Port(port), bytearray(), Health(temps=[0] * len(self.ids))

    # transactions
    def _collect(self, proto, want, size, timeout) -> dict:
        got, end = {}, time.monotonic() + timeout
        while len(got) < len(want):
            p = proto.parse(self.buf)
            if p is None:
                left = end - time.monotonic()
                if left <= 0:
                    break
                self.buf += self.port.read(left)
                continue
            st = proto.status(p[1], p[2])
            if st and p[0] in want and len(st[1]) == size:     # also skips our own echo on half-duplex adapters
                got[p[0]] = st[1]
                if st[0]:
                    self.health.errors[p[0]] = st[0]
        return got

    def _ask(self, proto, packet, want, size, timeout=None) -> dict:
        self.port.flush()
        self.buf.clear()
        self.port.write(packet)
        return self._collect(proto, set(want), size, timeout or self.timeout)

    def get(self, sid: int, addr: int, size: int, tries=3, proto=None) -> int:
        proto = proto or self.proto
        for _ in range(tries):
            r = self._ask(proto, proto.read(sid, addr, size), [sid], size, 0.02)
            if sid in r:
                return int.from_bytes(r[sid], "little")
        raise BusError(f"servo {sid} does not answer")

    def put(self, sid: int, addr: int, value: int, size: int, tries=3):
        for _ in range(tries):
            if sid in self._ask(self.proto, self.proto.write(sid, addr, value.to_bytes(size, "little")), [sid], 0, 0.03):
                return
        raise BusError(f"servo {sid} does not accept a write to register {addr}")

    def scan(self, ids=None) -> list[int]:
        found = []
        for i in ids or [*self.ids, *([IMU_ID] if self.has_imu else [])]:
            try:
                if i == IMU_ID:
                    self.get(i, *self.imu_at[1:], 2, self.imu_at[0])
                else:
                    self.get(i, *((0, 2) if self.kind == "xl330" else (3, 2)), tries=2)
                found.append(i)
            except BusError:
                pass
        return found

    def setup(self):
        """Settings the loop depends on. Torque must be off: the servos ignore the permanent ones otherwise."""
        for i in self.ids:
            if self.kind == "xl330":
                # answer at once (factory: 0.5 ms each), position mode, no low-voltage/over-voltage cut-out on a full pack
                for addr, size, want in ((9, 1, 0), (11, 1, 3), (63, 1, 52)):
                    if self.get(i, addr, size) != want:
                        self.put(i, addr, want, size)
                for addr, v in ((80, self.gain_d), (82, 0), (84, int(round(self.kp)))):     # D, I, P: lost at power off
                    self.put(i, addr, v, 2)
            else:
                self.put(i, 55, 1, 1)                # locked: gains below are not burnt into the EEPROM
                for addr, v in ((21, int(round(self.kp))), (22, self.gain_d), (23, 0), (41, 0)):
                    self.put(i, addr, v, 1)

    def torque(self, on: bool):
        """Every servo is told, whatever the others answer; then the silent ones are reported."""
        addr, bad = (64 if self.kind == "xl330" else 40), []
        for i in self.ids:
            try:
                self.put(i, addr, int(on), 1)
            except BusError:
                bad.append(i)
        if bad:
            raise BusError(f"torque {'on' if on else 'off'}: no answer from servo(s) {bad}")

    def read(self) -> Sensors:
        xl = self.kind == "xl330"
        size, want = (12 if xl else 8), set(self.ids)
        if xl:
            ids = ([IMU_ID] if self.has_imu else []) + self.ids
            got = self._ask(Dxl2, Dxl2.sync_read(ids, 124, 12), ids, 12)
            imu = got.pop(IMU_ID, None)
        else:
            proto, addr, n = self.imu_at
            imu = self._ask(proto, proto.read(IMU_ID, addr, n), [IMU_ID], n, 0.005).get(IMU_ID) if self.has_imu else None
            got = self._ask(Sts, Sts.sync_read(self.ids, 56, 8), want, 8)
        missing = sorted(want - set(got))
        if missing:
            raise BusError(f"no answer from servo(s) {missing}")
        if self.has_imu and imu is None:
            raise BusError("no answer from the IMU")
        if imu is not None and len(imu) == 15:
            if imu[13] & 7:                          # bit 0 starting up, 1 no contact with its sensor, 2 self test
                raise BusError(f"the IMU board reports trouble (status {imu[13]:#04x})")
            imu = imu[:12]
        raw = b"".join(got[i] for i in self.ids)
        if xl:
            a = np.frombuffer(raw, np.dtype([("pwm", "<i2"), ("ma", "<i2"), ("vel", "<i4"), ("pos", "<i4")]))
            ticks, vel = a["pos"].astype(float), a["vel"] * (0.229 * 2 * math.pi / 60)
        else:
            a = np.frombuffer(raw, np.dtype([("pos", "<u2"), ("vel", "<u2"), ("load", "<u2"), ("v", "u1"), ("t", "u1")]))
            s = lambda x: np.where(x & 0x8000, -(x & 0x7FFF).astype(float), x.astype(float))  # noqa: E731
            ticks, vel = s(a["pos"]), s(a["vel"]) * self.speed_unit
            self.health.volts, self.health.temps = float(a["v"].mean()) / 10, a["t"].tolist()
        pos = self.sign * (ticks - 2048) * TICK - self.zero
        gyro, gravity, yaw = self.imu.decode(imu) if self.has_imu else (np.zeros(3), np.array([0, 0, -1.0]), 0.0)
        return Sensors(pos.astype(np.float32), (self.sign * vel).astype(np.float32), gyro.astype(np.float32),
                       gravity.astype(np.float32), yaw)

    def write(self, pos: np.ndarray):
        ticks = np.clip(np.round(self.sign * (np.asarray(pos, float) + self.zero) / TICK + 2048), 0, 4095).astype(int)
        addr, size = (116, 4) if self.kind == "xl330" else (42, 2)
        self.port.write(self.proto.sync_write(addr, size, [(i, int(t).to_bytes(size, "little"))
                                                           for i, t in zip(self.ids, ticks)]))

    def slow(self) -> Health:
        """Voltage and temperature; XL330 needs its own read for them, so call it about once a second."""
        if self.kind == "xl330":
            got = self._ask(Dxl2, Dxl2.sync_read(self.ids, 144, 3), self.ids, 3)
            if len(got) == len(self.ids):
                self.health.volts = sum(int.from_bytes(b[:2], "little") for b in got.values()) / len(got) / 10
                self.health.temps = [got[i][2] for i in self.ids]
        return self.health

    def close(self):
        self.port.close()
