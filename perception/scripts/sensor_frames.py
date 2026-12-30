"""Read models/soccat/sensor_frames.yaml without a PyYAML dependency.

The file is written by generate_soccat_sdf.py and only holds flat
`key: scalar` and `key: [a, b, c]` lines, so this is not a general YAML parser.
"""

from __future__ import annotations

from pathlib import Path

SENSOR_FRAMES = Path(__file__).resolve().parents[1] / "models/soccat/sensor_frames.yaml"


def _scalar(text: str) -> float | str:
    try:
        return float(text)
    except ValueError:
        return text


def load_sensor_frames(path: Path = SENSOR_FRAMES) -> dict:
    """Return numbers as float, lists as lists of float, anything else as str."""
    out: dict = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        key, sep, value = line.partition(":")
        if not sep:
            raise ValueError(f"{path}: cannot parse line {line!r}")
        value = value.strip()
        if value.startswith("[") and value.endswith("]"):
            out[key.strip()] = [_scalar(v.strip()) for v in value[1:-1].split(",")]
        else:
            out[key.strip()] = _scalar(value)
    return out
