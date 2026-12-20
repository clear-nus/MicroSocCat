"""What belongs to one physical robot: serial port, servo kind, directions, zero offsets, IMU mounting, safety limits.
Lives on the robot (default ~/soccat/robot.yaml), is written by `calibrate` and never touched by a model update."""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import yaml

DEFAULT = {
    "robot": "soccat_01",
    "servo": {"kind": "xl330", "port": "/dev/ttyS2", "p_gain": None, "d_gain": 0, "hd1910_speed_steps": 1},
    "calibrated": False,
    "directions": {},          # servo id -> 1 or -1
    "zero_offsets": {},        # servo id -> rad
    "imu_mount": [[1, 0, 0], [0, 1, 0], [0, 0, 1]],    # rows: trunk x, y, z in the sensor's axes
    "safety": {"link_timeout_s": 0.5, "max_temp_c": 70, "min_volts": 6.4},
    "odometry": {"vx": 0.92, "vy": 1.0},               # real / asked speed; measured in simulation, not on the robot
}


def load(path: str | Path) -> dict:
    cfg = {k: (dict(v) if isinstance(v, dict) else v) for k, v in DEFAULT.items()}
    p = Path(path)
    if p.exists():
        for k, v in (yaml.safe_load(p.read_text()) or {}).items():
            if k not in cfg:
                raise ValueError(f"{p}: unknown setting {k!r}")
            cfg[k] = {**cfg[k], **(v or {})} if isinstance(cfg[k], dict) else v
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
    kp = s["p_gain"] or (pack.kp if s["kind"] == "xl330" else 8)     # HD-1910: 8 walked best in simulation
    return {"port": s["port"], "kind": s["kind"], "ids": pack.servo_ids, "kp": kp,
            "cal": {"directions": cfg["directions"], "zero_offsets": cfg["zero_offsets"], "imu_mount": cfg["imu_mount"],
                    "d_gain": s["d_gain"], "hd1910_speed_steps": s["hd1910_speed_steps"]}}
