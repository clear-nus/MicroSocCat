"""What belongs to one physical robot: serial port, servo kind, directions, zero offsets, IMU mounting, safety limits.
Lives on the robot (default ~/soccat/robot.yaml), is written by `calibrate` and never touched by a model update."""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import yaml

DEFAULT = {
    "robot": "soccat_01",
    "servo": {"kind": "xl330", "port": "/dev/ttyS2", "p_gain": None, "d_gain": 0, "hd1910_speed_steps": 1,
              "bus_volts": None},                         # None: straight from the battery; 6: a 6 V converter feeds the servos
    # the IMU board on the servo bus. protocol dxl or feetech (None: the servos' own); gyro degrees/s per count: 0.0175 for
    # Pollen's and microduck-replica's boards, 0.06098 (1/16.4) for Qinmo's
    "imu": {"protocol": None, "gyro_dps": 0.0175},
    "calibrated": False,
    "directions": {},          # servo id -> 1 or -1
    "zero_offsets": {},        # servo id -> rad
    "imu_mount": [[1, 0, 0], [0, 1, 0], [0, 0, 1]],    # rows: trunk x, y, z in the sensor's axes
    "safety": {"link_timeout_s": 0.5, "max_temp_c": 70, "min_volts": None},
    "odometry": {"vx": None, "vy": 1.0},               # real / asked speed. None: as in simulation, 0.92 XL330, 0.75 HD-1910
}


def limits(cfg: dict) -> tuple[dict, dict]:
    """safety and odometry with the settings left open (None) filled in for this robot's servos and supply."""
    v, hd = cfg["servo"]["bus_volts"], cfg["servo"]["kind"] == "hd1910"
    safety, odo = dict(cfg["safety"]), dict(cfg["odometry"])
    if safety["min_volts"] is None:      # behind a converter a drop means it cannot keep up; it does not show the battery's charge
        safety["min_volts"] = 6.4 if v is None else round(0.9 * float(v), 2)
    if odo["vx"] is None:
        odo["vx"] = 0.75 if hd else 0.92
    return safety, odo


def load(path: str | Path) -> dict:
    cfg = {k: (dict(v) if isinstance(v, dict) else v) for k, v in DEFAULT.items()}
    p = Path(path)
    if p.exists():
        for k, v in (yaml.safe_load(p.read_text()) or {}).items():
            if k not in cfg:
                raise ValueError(f"{p}: unknown setting {k!r}")
            cfg[k] = {**cfg[k], **(v or {})} if isinstance(cfg[k], dict) else v
    if cfg["imu"]["protocol"] not in (None, "dxl", "feetech"):
        raise ValueError(f"{p}: imu protocol must be dxl or feetech")
    if cfg["servo"]["kind"] == "xl330" and cfg["imu"]["protocol"] == "feetech":
        raise ValueError(f"{p}: an IMU board in Feetech mode does not work on a bus of XL330s; switch the board to Dynamixel")
    for k in ("directions", "zero_offsets"):
        cfg[k] = {int(i): v for i, v in cfg[k].items()}
    if any(v not in (1, -1) for v in cfg["directions"].values()):
        raise ValueError(f"{p}: directions must be 1 or -1")
    m = np.array(cfg["imu_mount"], float)
    if m.shape != (3, 3) or not np.allclose(m @ m.T, np.eye(3), atol=0.02) or np.linalg.det(m) < 0:
        raise ValueError(f"{p}: imu_mount is not a rotation matrix")
    return cfg


def save(path: str | Path, cfg: dict):
    p = Path(path)
    tmp = p.with_suffix(".tmp")
    tmp.write_text("# Calibration of this one robot. Written by `python -m soccat_runtime calibrate`.\n"
                   + yaml.safe_dump(cfg, sort_keys=False, default_flow_style=None))
    os.replace(tmp, p)


def body_args(cfg: dict, pack) -> dict:
    s = cfg["servo"]
    # HD-1910: 8 walked best in simulation at 7.4 V. The gain sets a share of the supply, so a lower one needs more
    kp = s["p_gain"] or (pack.kp if s["kind"] == "xl330" else round(8 * 7.4 / float(s["bus_volts"] or 7.4)))
    return {"port": s["port"], "kind": s["kind"], "ids": pack.servo_ids, "kp": kp,
            "cal": {"directions": cfg["directions"], "zero_offsets": cfg["zero_offsets"], "imu_mount": cfg["imu_mount"],
                    "imu_protocol": cfg["imu"]["protocol"] or ("dxl" if s["kind"] == "xl330" else "feetech"), "gyro_dps": cfg["imu"]["gyro_dps"],
                    "d_gain": s["d_gain"], "hd1910_speed_steps": s["hd1910_speed_steps"]}}
