"""Make a policy pack listed in policies/packs.yaml available as policies/.cache/<name>/.

    uv run tools/fetch_pack.py                       # list packs
    uv run tools/fetch_pack.py microduck-baseline    # fetch one (skips files already present)
    uv run tools/fetch_pack.py microduck-baseline microduck-velocity-s42
    uv run tools/fetch_pack.py --all
    uv run tools/fetch_pack.py microduck-baseline --force

A pack is a manifest.json (Microduck schema 2) plus the ONNX files it names, either in a Hugging
Face model repo (`repo` + `revision`; public repos need no token, private ones read HF_TOKEN) or
committed in this repo (`path`; .cache/<name> becomes a symlink to it).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.request
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
PACKS = ROOT / "policies" / "packs.yaml"
CACHE = ROOT / "policies" / ".cache"


def _get(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "soccat-fetch-pack"})
    token = os.environ.get("HF_TOKEN")
    if token:
        req.add_header("Authorization", f"Bearer {token}")
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.read()


def _check_not_lfs_pointer(path: Path) -> None:
    with path.open("rb") as f:
        if f.read(40).startswith(b"version https://git-lfs"):
            sys.exit(f"{path} is a Git LFS pointer, not the model: run `git lfs install && git lfs pull`, "
                     "or re-clone (policies/ ONNX files are plain git since 2026-12)")


def link_local(name: str, spec: dict) -> Path:
    src = ROOT / spec["path"]
    manifest = json.loads((src / "manifest.json").read_text())
    files = [p["file"] for p in manifest.get("policies", [])]
    for f in files:
        _check_not_lfs_pointer(src / f)
    out = CACHE / name
    CACHE.mkdir(parents=True, exist_ok=True)
    if out.is_symlink() or out.is_file():
        out.unlink()
    elif out.exists():
        sys.exit(f"{out} is a directory; remove it so it can link to {spec['path']}")
    out.symlink_to(os.path.relpath(src, CACHE), target_is_directory=True)
    print(f"{name}: {len(files)} policies, obs_len={manifest.get('obs_len')}, "
          f"action_len={manifest.get('action_len')} -> {out.relative_to(ROOT)} (link to {spec['path']})")
    return out


def fetch(name: str, spec: dict, force: bool) -> Path:
    if "path" in spec:
        return link_local(name, spec)
    repo, rev = spec["repo"], spec["revision"]
    out = CACHE / name
    out.mkdir(parents=True, exist_ok=True)
    base = f"https://huggingface.co/{repo}/resolve/{rev}"

    manifest_bytes = _get(f"{base}/manifest.json")
    manifest = json.loads(manifest_bytes)
    (out / "manifest.json").write_bytes(manifest_bytes)

    files = [p["file"] for p in manifest.get("policies", [])]
    for f in files:
        dest = out / f
        if dest.exists() and not force:
            print(f"  have  {f}")
            continue
        dest.write_bytes(_get(f"{base}/{f}"))
        print(f"  got   {f} ({dest.stat().st_size // 1024} KiB)")

    (out / "SOURCE").write_text(f"{repo}@{rev}\n")
    print(f"{name}: {len(files)} policies, obs_len={manifest.get('obs_len')}, "
          f"action_len={manifest.get('action_len')} -> {out.relative_to(ROOT)}")
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("names", nargs="*", metavar="name")
    ap.add_argument("--all", action="store_true", help="fetch every pack in packs.yaml")
    ap.add_argument("--force", action="store_true", help="re-download files already present")
    args = ap.parse_args()

    packs = yaml.safe_load(PACKS.read_text())["packs"]
    names = list(packs) if args.all else args.names
    if not names:
        for n, s in packs.items():
            where = s["path"] if "path" in s else f"{s['repo']}@{s['revision'][:7]}"
            print(f"{n:24} {where}  {s.get('description', '')}")
        return 0
    unknown = [n for n in names if n not in packs]
    if unknown:
        print(f"unknown pack(s) {', '.join(unknown)}; known: {', '.join(packs)}", file=sys.stderr)
        return 1
    for n in names:
        fetch(n, packs[n], args.force)
    return 0


if __name__ == "__main__":
    sys.exit(main())
