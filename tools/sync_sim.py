"""Copy robot.yaml and hardware/stl into soccat_rl, rebuild the MJCF, run the checks.

  uv run tools/sync_sim.py            # sync + build + checks
  uv run tools/sync_sim.py --no-check # sync + build only

The sim keeps its own copies so soccat_rl stays trainable on its own (HF Jobs,
a lab GPU box) without the umbrella repo. Commit the result inside soccat_rl,
then bump the submodule pointer here.
"""

from __future__ import annotations

import argparse
import filecmp
import shutil
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
STL = ROOT / "hardware" / "stl"
SIM = ROOT / "soccat_rl"
ROBOT_DIR = SIM / "src" / "mjlab_microduck" / "robot" / "soccat_v15"   # the model robot.yaml describes (v1.5)
SCENE = ROBOT_DIR / "scene_soccat.xml"
UV = ["uv", "run", "--no-project", "--with", "mujoco", "--with", "numpy", "--with", "pyyaml", "python"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-check", action="store_true")
    args = ap.parse_args()

    robot = yaml.safe_load((ROOT / "robot.yaml").read_text())
    needed = {m for meshes in robot["links"].values() for m in meshes}
    missing = sorted(m for m in needed if not (STL / f"{m}.stl").exists())
    if missing:
        print("missing STLs in hardware/stl:", ", ".join(missing))
        return 1

    assets = ROBOT_DIR / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    changed = 0
    for m in sorted(needed):
        src, dst = STL / f"{m}.stl", assets / f"{m}.stl"
        if not dst.exists() or not filecmp.cmp(src, dst, shallow=False):
            shutil.copy2(src, dst)
            changed += 1
    stale = sorted(p.name for p in assets.glob("*.stl") if p.stem not in needed)
    for name in stale:
        (assets / name).unlink()

    # Convex collision pieces of the concave meshes (hardware/stl/collision/<mesh>_<n>.stl).
    pieces = {p.name for p in (STL / "collision").glob("*.stl") if p.stem.rsplit("_", 1)[0] in needed}
    (assets / "collision").mkdir(exist_ok=True)
    for name in sorted(pieces):
        src, dst = STL / "collision" / name, assets / "collision" / name
        if not dst.exists() or not filecmp.cmp(src, dst, shallow=False):
            shutil.copy2(src, dst)
            changed += 1
    for p in (assets / "collision").glob("*.stl"):
        if p.name not in pieces:
            p.unlink()
            stale.append(f"collision/{p.name}")

    header = "# GENERATED COPY of the umbrella repo's robot.yaml (tools/sync_sim.py). Edit the original.\n"
    (ROBOT_DIR / "robot.yaml").write_text(header + (ROOT / "robot.yaml").read_text())
    print(f"synced robot.yaml, {changed} STL(s) updated, {len(stale)} removed")

    subprocess.run(UV + ["build_mjcf.py"], cwd=ROBOT_DIR, check=True)
    if not args.no_check:
        subprocess.run(UV + ["scripts/soccat_check.py", str(SCENE)], cwd=SIM, check=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
