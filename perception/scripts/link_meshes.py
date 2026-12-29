#!/usr/bin/env python3
"""Point the Gazebo model at the v1.5 visual meshes without copying them into git."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC_CANDIDATES = [
    ROOT / "soccat_rl/src/mjlab_microduck/robot/soccat_v15/assets",
    ROOT / "hardware/stl",
]
DST = ROOT / "perception/models/soccat/meshes"


def main() -> None:
    src = next((p for p in SRC_CANDIDATES if p.is_dir() and any(p.glob("*.stl"))), None)
    if src is None:
        raise SystemExit(
            "No SoCCat STL meshes found. Clone with --recurse-submodules "
            "(and git lfs pull if meshes are pointers)."
        )
    DST.mkdir(parents=True, exist_ok=True)
    linked = 0
    for stl in sorted(src.glob("*.stl")):
        target = DST / stl.name
        if target.is_symlink() or target.exists():
            if target.is_symlink() and target.resolve() == stl.resolve():
                linked += 1
                continue
            target.unlink()
        target.symlink_to(stl.resolve())
        linked += 1
    print(f"linked {linked} meshes from {src} -> {DST}")


if __name__ == "__main__":
    main()
