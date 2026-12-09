"""Download a policy pack listed in policies/packs.yaml into policies/.cache/<name>/.

    uv run tools/fetch_pack.py                       # list packs
    uv run tools/fetch_pack.py microduck-baseline    # fetch one (skips files already present)
    uv run tools/fetch_pack.py microduck-baseline --force

A pack is a Hugging Face model repo holding manifest.json (Microduck schema 2) and the ONNX
files it names. Public repos need no token; for private ones set HF_TOKEN.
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


def fetch(name: str, spec: dict, force: bool) -> Path:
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
    ap.add_argument("name", nargs="?")
    ap.add_argument("--force", action="store_true", help="re-download files already present")
    args = ap.parse_args()

    packs = yaml.safe_load(PACKS.read_text())["packs"]
    if not args.name:
        for n, s in packs.items():
            print(f"{n:24} {s['repo']}@{s['revision'][:7]}  {s.get('description', '')}")
        return 0
    if args.name not in packs:
        print(f"unknown pack {args.name!r}; known: {', '.join(packs)}", file=sys.stderr)
        return 1
    fetch(args.name, packs[args.name], args.force)
    return 0


if __name__ == "__main__":
    sys.exit(main())
