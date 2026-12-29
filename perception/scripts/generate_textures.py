#!/usr/bin/env python3
"""Write small procedural textures for the VIO test room. No external images."""

from __future__ import annotations

import struct
import zlib
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "worlds/materials/textures"


def write_png(path: Path, rgb: bytes, w: int, h: int) -> None:
    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    raw = b"".join(b"\x00" + rgb[y * w * 3 : (y + 1) * w * 3] for y in range(h))
    path.write_bytes(
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(raw, 9))
        + chunk(b"IEND", b"")
    )


def floor_tex(w=512, h=512) -> bytes:
    """High-contrast tiles. The head camera looks 20 deg down, so the floor is
    most of the image and needs unique corners for KLT tracking."""
    px = bytearray(w * h * 3)
    palette = [
        (214, 196, 150),
        (92, 64, 40),
        (176, 92, 58),
        (70, 96, 78),
        (48, 52, 60),
        (200, 170, 90),
    ]
    for y in range(h):
        for x in range(w):
            tx, ty = x // 32, y // 32
            base = palette[(tx * 3 + ty * 5) % len(palette)]
            grain = ((x * 13 + y * 7) ^ (tx * 17 + ty)) & 11
            r, g, b = base[0] + grain, base[1] + grain // 2, base[2] + grain // 3
            if (x % 32) < 2 or (y % 32) < 2:
                r, g, b = 28, 24, 20
            # sparse unique marks
            if ((x * 17 + y * 31) % 97) == 0:
                r, g, b = 240, 230, 210
            # larger unique blobs so a repeating tile grid cannot slide
            if ((x - 70) ** 2 + (y - 90) ** 2) < 180 or ((x - 400) ** 2 + (y - 300) ** 2) < 260:
                r, g, b = 20, 20, 24
            if ((x - 250) ** 2 + (y - 180) ** 2) < 120:
                r, g, b = 230, 40, 40
            i = (y * w + x) * 3
            px[i : i + 3] = bytes((max(0, min(255, r)), max(0, min(255, g)), max(0, min(255, b))))
    return bytes(px)


def wall_tex(w=512, h=512, tint=(210, 200, 180)) -> bytes:
    px = bytearray(w * h * 3)
    for y in range(h):
        for x in range(w):
            n = ((x * 3 + y * 5) ^ (x + 17 * y)) & 7
            r, g, b = tint[0] + n, tint[1] + n, tint[2] + n
            # brick-like mortar
            row = y // 28
            ox = 16 if row % 2 else 0
            if (y % 28) < 2 or ((x + ox) % 48) < 2:
                r, g, b = 150, 140, 125
            i = (y * w + x) * 3
            px[i : i + 3] = bytes((max(0, min(255, r)), max(0, min(255, g)), max(0, min(255, b))))
    return bytes(px)


def poster_tex(w=256, h=256, seed=1) -> bytes:
    px = bytearray(w * h * 3)
    for y in range(h):
        for x in range(w):
            band = ((x // 16) + (y // 16) + seed) % 5
            palette = [
                (30, 30, 30),
                (200, 40, 40),
                (40, 90, 180),
                (230, 200, 40),
                (40, 150, 80),
            ]
            r, g, b = palette[band]
            if 20 < x < w - 20 and 20 < y < h - 20 and ((x // 8) + (y // 8) + seed) % 3 == 0:
                r, g, b = 240, 240, 230
            # checker corner
            if x < 48 and y < 48:
                r, g, b = (20, 20, 20) if ((x // 8) + (y // 8)) % 2 == 0 else (240, 240, 240)
            i = (y * w + x) * 3
            px[i : i + 3] = bytes((r, g, b))
    return bytes(px)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    write_png(OUT / "floor.png", floor_tex(), 512, 512)
    write_png(OUT / "wall.png", wall_tex(), 512, 512)
    write_png(OUT / "wall_b.png", wall_tex(tint=(186, 198, 206)), 512, 512)
    write_png(OUT / "poster_a.png", poster_tex(seed=1), 256, 256)
    write_png(OUT / "poster_b.png", poster_tex(seed=3), 256, 256)
    write_png(OUT / "poster_c.png", poster_tex(seed=7), 256, 256)
    print(f"wrote textures in {OUT}")


if __name__ == "__main__":
    main()
