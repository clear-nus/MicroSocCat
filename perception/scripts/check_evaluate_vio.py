#!/usr/bin/env python3
"""Offline self-check for evaluate_vio.py on synthetic TUM files.

Needs numpy only, no ROS or Gazebo:
  python3 perception/scripts/check_evaluate_vio.py

Ground truth is a trunk path with yaw, pitch and bob. The estimate is the IMU
pose on that path, seen from a yawed and shifted odometry frame, plus a known
drift that starts after the first second.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

EVAL = Path(__file__).resolve().parent / "evaluate_vio.py"
IMU = np.array([0.01498, 0.0, 0.03744])
ODOM_YAW = 2.5
ODOM_SHIFT = np.array([1.0, -2.0, 0.3])


def rot_zy(yaw: float, pitch: float) -> np.ndarray:
    cy, sy, cp, sp = np.cos(yaw), np.sin(yaw), np.cos(pitch), np.sin(pitch)
    return np.array([[cy * cp, -sy, cy * sp], [sy * cp, cy, sy * sp], [-sp, 0.0, cp]])


def quat_zy(yaw: float, pitch: float) -> list[float]:
    cy, sy, cp, sp = np.cos(yaw / 2), np.sin(yaw / 2), np.cos(pitch / 2), np.sin(pitch / 2)
    return [-sy * sp, cy * sp, sy * cp, cy * cp]


def write_case(folder: Path, drift: np.ndarray, scale: float = 1.0, jitter_m: float = 0.0) -> None:
    t = np.arange(0.0, 20.0, 0.02)
    yaw = 0.4 + 2 * np.pi * np.clip((t - 1.0) / 19.0, 0, None)
    pitch = 0.05 * np.sin(2 * np.pi * 1.6 * t)
    trunk = np.column_stack([np.sin(yaw), -np.cos(yaw), 0.12 + 0.006 * np.sin(10 * t)])
    ramp = np.clip((t - 1.0) / (t[-1] - 1.0), 0, None)
    to_odom = rot_zy(ODOM_YAW, 0.0).T
    noise = np.random.default_rng(0).normal(0.0, jitter_m, (len(t), 3))
    gt_lines, est_lines = [], []
    for i in range(len(t)):
        imu = trunk[i] + rot_zy(yaw[i], pitch[i]) @ IMU + ramp[i] * drift
        est = to_odom @ (scale * imu + noise[i] - ODOM_SHIFT)
        for lines, p, q in (
            (gt_lines, trunk[i], quat_zy(yaw[i], pitch[i])),
            (est_lines, est, quat_zy(yaw[i] - ODOM_YAW, pitch[i])),
        ):
            lines.append(" ".join(f"{v:.9f}" for v in [t[i], *p, *q]))
    (folder / "gt.tum").write_text("\n".join(gt_lines) + "\n")
    (folder / "est.tum").write_text("\n".join(est_lines) + "\n")


def evaluate(drift: np.ndarray, *extra: str, scale: float = 1.0, jitter_m: float = 0.0) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        write_case(folder, drift, scale, jitter_m)
        cmd = [sys.executable, str(EVAL), "--est", str(folder / "est.tum"), "--gt", str(folder / "gt.tum")]
        cmd += ["--out-json", str(folder / "m.json"), "--out-plot", str(folder / "p.png"), *extra]
        run = subprocess.run(cmd, capture_output=True, text=True)
        # Metrics are written before the plot, so only a missing matplotlib is tolerated.
        if run.returncode != 0 and "No module named 'matplotlib'" not in run.stderr:
            raise SystemExit(run.stderr)
        return json.loads((folder / "m.json").read_text())


def check(name: str, ok: bool) -> None:
    print(("ok    " if ok else "FAIL  ") + name)
    if not ok:
        raise SystemExit(1)


def main() -> None:
    perfect = evaluate(np.zeros(3))
    check("perfect estimate has zero ATE", perfect["ate_rmse_m"] < 1e-6)
    check("perfect estimate has zero start-aligned drift", perfect["final_drift_start_aligned_m"] < 1e-6)
    check("metrics record the IMU shift", perfect["gt_moved_to_imu_frame"] is True)

    raw = evaluate(np.zeros(3), "--no-gt-to-imu")
    check("--no-gt-to-imu is recorded", raw["gt_moved_to_imu_frame"] is False)
    check("without the shift the lever arm shows up as error", raw["ate_rmse_m"] > 1e-3)

    drift = np.array([0.20, -0.10, 0.05])
    size = float(np.linalg.norm(drift))
    m = evaluate(drift)
    check("start-aligned drift equals the injected drift", abs(m["final_drift_start_aligned_m"] - size) < 1e-6)
    pct = 100.0 * size / m["gt_path_length_m"]
    check("percent uses path length", abs(m["final_drift_start_aligned_percent_of_path"] - pct) < 1e-3)
    check("whole-path alignment understates it", m["final_drift_m"] < 0.8 * size)
    print(f"injected {size:.3f} m, start-aligned {m['final_drift_start_aligned_m']:.3f} m, "
          f"whole-path {m['final_drift_m']:.3f} m")

    big = evaluate(np.zeros(3), scale=1.1)
    check("a 10 % too big estimate has a 10 % scale error", abs(big["scale_error_percent"] - 10.0) < 0.1)
    check("and a 1.1 path length ratio", abs(big["path_length_ratio_est_over_gt"] - 1.1) < 0.01)
    shaky = evaluate(np.zeros(3), jitter_m=0.003)
    check("3 mm of pose jitter does not lengthen the path", abs(shaky["path_length_ratio_est_over_gt"] - 1.0) < 0.02)
    check("or change the scale", abs(shaky["scale_error_percent"]) < 0.5)


if __name__ == "__main__":
    main()
