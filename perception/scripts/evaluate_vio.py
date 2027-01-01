#!/usr/bin/env python3
"""Compare an OpenVINS trajectory with Gazebo ground truth.

Reads TUM files:
  timestamp tx ty tz qx qy qz qw

Reports ATE RMSE after SE(3) alignment, final drift, path length, and
relative pose error. Writes metrics JSON and a trajectory plot.
Ground truth is evaluation-only.

Final drift is the position error at the last associated pose. It is reported
under two alignments, each also as a percent of ground-truth path length:

  final_drift_m, final_drift_percent_of_path
      After the whole-path SE(3) alignment that ATE uses. The fit includes the
      end of the path, so it absorbs part of the drift and understates it.
  final_drift_start_aligned_m, final_drift_start_aligned_percent_of_path
      Only the start is aligned: a yaw about gravity, averaged over the first
      second of poses, and the position of the first pose. Roll and pitch are
      left alone because gravity already fixes them for the estimator. This is
      the error a user of the odometry would see.

Gazebo ground truth tracks the trunk_base origin, while /ov_msckf/odomimu is
the IMU pose. Ground-truth positions are therefore moved to the IMU first,
p_imu = p_trunk + R_gt * imu_xyz_trunk, with the offset read from
models/soccat/sensor_frames.yaml. --no-gt-to-imu turns this off.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from sensor_frames import load_sensor_frames

# trunk_imu position in trunk_base, used if sensor_frames.yaml cannot be read.
DEFAULT_IMU_XYZ_TRUNK = (0.01498, 0.0, 0.03744)
START_WINDOW_S = 1.0


def load_tum(path: Path) -> np.ndarray:
    rows = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = [float(x) for x in line.split()]
        if len(parts) >= 8:
            rows.append(parts[:8])
    if not rows:
        raise SystemExit(f"no poses in {path}")
    return np.asarray(rows, dtype=float)


def associate(est: np.ndarray, gt: np.ndarray, max_dt: float = 0.05):
    pairs_e = []
    pairs_g = []
    j = 0
    for row in est:
        t = row[0]
        while j + 1 < len(gt) and abs(gt[j + 1, 0] - t) <= abs(gt[j, 0] - t):
            j += 1
        if abs(gt[j, 0] - t) <= max_dt:
            pairs_e.append(row)
            pairs_g.append(gt[j])
    if len(pairs_e) < 5:
        raise SystemExit(f"only {len(pairs_e)} associated poses")
    return np.asarray(pairs_e), np.asarray(pairs_g)


def umeyama_se3(src: np.ndarray, dst: np.ndarray):
    """Rigid alignment of src onto dst. src, dst: Nx3."""
    mu_s = src.mean(axis=0)
    mu_d = dst.mean(axis=0)
    xs = src - mu_s
    xd = dst - mu_d
    cov = xs.T @ xd / len(src)
    u, _, vt = np.linalg.svd(cov)
    r = vt.T @ u.T
    if np.linalg.det(r) < 0:
        vt[-1, :] *= -1
        r = vt.T @ u.T
    t = mu_d - r @ mu_s
    aligned = (r @ src.T).T + t
    return aligned, r, t


def quat_to_rot(q: np.ndarray) -> np.ndarray:
    """Nx4 quaternions (x, y, z, w) to Nx3x3 body-to-world rotations."""
    x, y, z, w = (q / np.linalg.norm(q, axis=1, keepdims=True)).T
    return np.stack(
        [
            np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], axis=-1),
            np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], axis=-1),
            np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], axis=-1),
        ],
        axis=-2,
    )


def load_imu_offset() -> tuple[np.ndarray, str]:
    """IMU position in trunk_base, and where it came from."""
    try:
        xyz = np.asarray(load_sensor_frames()["imu_xyz_trunk"], dtype=float)
        if xyz.shape != (3,):
            raise ValueError(f"imu_xyz_trunk has shape {xyz.shape}")
        return xyz, "sensor_frames.yaml"
    except (OSError, KeyError, ValueError) as exc:
        print(f"warning: using built-in IMU offset, sensor_frames.yaml: {exc!r}", file=sys.stderr)
        return np.asarray(DEFAULT_IMU_XYZ_TRUNK), "built-in default"


def shift_to_imu(gt: np.ndarray, imu_xyz: np.ndarray) -> np.ndarray:
    """Move trunk_base positions to the IMU. The frames share an orientation."""
    out = gt.copy()
    out[:, 1:4] += quat_to_rot(gt[:, 4:8]) @ imu_xyz
    return out


def align_start(est: np.ndarray, gt: np.ndarray, window_s: float = START_WINDOW_S):
    """Align est onto gt with yaw and position at the start only.

    Returns aligned positions and the yaw applied. The yaw is the least-squares
    rotation about z over the first window_s of associated poses.
    """
    n = max(1, int(np.count_nonzero(est[:, 0] <= est[0, 0] + window_s)))
    rel = quat_to_rot(gt[:n, 4:8]) @ quat_to_rot(est[:n, 4:8]).transpose(0, 2, 1)
    m = rel.sum(axis=0)
    yaw = float(np.arctan2(m[1, 0] - m[0, 1], m[0, 0] + m[1, 1]))
    c, s = np.cos(yaw), np.sin(yaw)
    rz = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    return (est[:, 1:4] - est[0, 1:4]) @ rz.T + gt[0, 1:4], yaw


PATH_STEP_S = 0.2


def path_length(tum: np.ndarray, step_s: float = PATH_STEP_S) -> float:
    """Distance travelled, from poses about step_s apart.

    Summing every pose would count the estimate's pose-to-pose jitter as travel: OpenVINS publishes at the IMU
    rate (200 Hz), so a few mm of jitter per pose adds 10 to 20 % to the length of a slow drive.
    """
    if len(tum) < 2:
        return 0.0
    idx = np.unique(np.searchsorted(tum[:, 0], np.arange(tum[0, 0], tum[-1, 0], step_s)))
    idx = np.append(idx[idx < len(tum)], len(tum) - 1)
    xyz = tum[np.unique(idx), 1:4]
    return float(np.linalg.norm(np.diff(xyz, axis=0), axis=1).sum())


def sim3_scale(src: np.ndarray, dst: np.ndarray) -> float:
    """Scale of the least-squares similarity fit of src onto dst (Umeyama 1991). Below 1: src is too big."""
    xs = src - src.mean(axis=0)
    xd = dst - dst.mean(axis=0)
    u, d, vt = np.linalg.svd(xd.T @ xs / len(src))
    e = np.ones(3)
    if np.linalg.det(u) * np.linalg.det(vt) < 0:
        e[-1] = -1.0
    return float((d * e).sum() / max((xs * xs).sum() / len(src), 1e-12))


def rpe_rmse(est: np.ndarray, gt: np.ndarray, delta_m: float = 0.3) -> float:
    """Translational RPE over segments of about delta_m of ground-truth travel."""
    errs = []
    dist = 0.0
    start = 0
    for i in range(1, len(gt)):
        dist += float(np.linalg.norm(gt[i, 1:4] - gt[i - 1, 1:4]))
        if dist >= delta_m:
            de = est[i, 1:4] - est[start, 1:4]
            dg = gt[i, 1:4] - gt[start, 1:4]
            errs.append(np.linalg.norm(de - dg))
            start = i
            dist = 0.0
    if not errs:
        return float("nan")
    e = np.asarray(errs)
    return float(np.sqrt(np.mean(e * e)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--est", required=True)
    ap.add_argument("--gt", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--out-plot", required=True)
    ap.add_argument("--init-note", default="")
    ap.add_argument(
        "--no-gt-to-imu",
        action="store_true",
        help="compare against the raw trunk_base ground truth instead of moving it to the IMU",
    )
    args = ap.parse_args()

    est = load_tum(Path(args.est))
    gt = load_tum(Path(args.gt))
    gt_frame = {"gt_moved_to_imu_frame": not args.no_gt_to_imu}
    if not args.no_gt_to_imu:
        imu_xyz, source = load_imu_offset()
        gt = shift_to_imu(gt, imu_xyz)
        gt_frame["gt_imu_offset_trunk_m"] = imu_xyz.tolist()
        gt_frame["gt_imu_offset_source"] = source
    est_a, gt_a = associate(est, gt)
    aligned, _, _ = umeyama_se3(est_a[:, 1:4], gt_a[:, 1:4])

    err = np.linalg.norm(aligned - gt_a[:, 1:4], axis=1)
    ate = float(np.sqrt(np.mean(err * err)))
    ate_mean = float(np.mean(err))
    ate_max = float(np.max(err))
    final_drift = float(np.linalg.norm(aligned[-1] - gt_a[-1, 1:4]))
    start_aligned, _ = align_start(est_a, gt_a)
    final_drift_start = float(np.linalg.norm(start_aligned[-1] - gt_a[-1, 1:4]))
    gt_len = path_length(gt_a)
    est_len = path_length(est_a)
    # end-to-start closure on ground truth and estimate, after alignment
    gt_close = float(np.linalg.norm(gt_a[-1, 1:4] - gt_a[0, 1:4]))
    est_close = float(np.linalg.norm(aligned[-1] - aligned[0]))
    rpe = rpe_rmse(
        np.column_stack([est_a[:, 0], aligned, est_a[:, 4:8]]),
        gt_a,
    )
    drift_pct = 100.0 * final_drift / gt_len if gt_len > 1e-6 else float("nan")
    drift_start_pct = 100.0 * final_drift_start / gt_len if gt_len > 1e-6 else float("nan")
    # Scale diagnostic only. Primary ATE stays SE3, with no scale correction.
    scale = sim3_scale(est_a[:, 1:4], gt_a[:, 1:4])

    metrics = {
        "associated_poses": int(len(est_a)),
        "estimate_poses": int(len(est)),
        "ground_truth_poses": int(len(gt)),
        "ate_rmse_m": ate,
        "ate_mean_m": ate_mean,
        "ate_max_m": ate_max,
        "final_drift_m": final_drift,
        "final_drift_percent_of_path": drift_pct,
        "final_drift_start_aligned_m": final_drift_start,
        "final_drift_start_aligned_percent_of_path": drift_start_pct,
        "rpe_rmse_m_per_0.3m": rpe,
        "gt_path_length_m": gt_len,
        "est_path_length_m": est_len,
        "path_length_ratio_est_over_gt": (est_len / gt_len) if gt_len > 1e-6 else float("nan"),
        "sim3_scale_diagnostic": scale,
        "scale_error_percent": 100.0 * (1.0 / scale - 1.0),
        "gt_loop_closure_m": gt_close,
        "est_loop_closure_m": est_close,
        "alignment": "SE3 Umeyama, no scale",
        "start_alignment": f"yaw over first {START_WINDOW_S:g} s, position of first pose, no scale",
        **gt_frame,
        "init_note": args.init_note,
    }
    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(metrics, indent=2) + "\n")

    # Imported here so the metrics are written even where matplotlib is missing.
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7.2, 6.2))
    ax.plot(gt_a[:, 1], gt_a[:, 2], label="ground truth", color="#1f4e79", lw=2)
    ax.plot(aligned[:, 0], aligned[:, 1], label="OpenVINS (SE3 aligned)", color="#c45c26", lw=1.6)
    ax.scatter([gt_a[0, 1]], [gt_a[0, 2]], c="#1f4e79", s=30, zorder=3)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_title(f"SoCCat VIO vs ground truth\nATE RMSE {ate:.3f} m, final drift {final_drift:.3f} m")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    Path(args.out_plot).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out_plot, dpi=140)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
