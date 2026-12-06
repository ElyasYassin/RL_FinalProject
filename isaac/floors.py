"""Floor textures for Isaac renders. Visual only: the lidar scans at 0.14 m and never sees
the floor, and the floor's physics material stays the track's tile material.

Every texture is seamless and covers TEX_M x TEX_M, the same mapping as the tile floor in
track.py (st = xy / TEX_M), so the track floor and the room floor line up.

  rel, roughness = ensure_floor(assets_dir, kind)    # kind in KINDS
"""

from __future__ import annotations

import os

import numpy as np
from PIL import Image, ImageFilter

from track import TILE, TILES_PER_TEX, make_tile_texture

TEX_M = TILE * TILES_PER_TEX          # 1.2192 m
KINDS = ("vct", "checker", "concrete", "wood", "carpet", "asphalt")
ROUGHNESS = {"vct": 0.35, "checker": 0.33, "concrete": 0.3, "wood": 0.4, "carpet": 0.95, "asphalt": 0.85}


def periodic_noise(n: int, sigma_px: float, rng: np.random.Generator) -> np.ndarray:
    """Seamless smooth noise, zero mean, unit std (Gaussian low-pass of white noise via FFT)."""
    f = np.fft.fft2(rng.normal(0, 1, (n, n)))
    k = np.fft.fftfreq(n)
    kx, ky = np.meshgrid(k, k)
    f *= np.exp(-2 * (np.pi * sigma_px) ** 2 * (kx ** 2 + ky ** 2))
    out = np.real(np.fft.ifft2(f))
    return (out - out.mean()) / (out.std() + 1e-9)


def _flecks(img, rng, colors_counts, rmax=2):
    n = img.shape[0]
    for color, count in colors_counts:
        ys, xs = rng.integers(0, n, count), rng.integers(0, n, count)
        rs = rng.integers(1, rmax + 1, count)
        for y, x, r in zip(ys, xs, rs):
            yy = np.arange(y - r, y + r) % n
            xx = np.arange(x - r, x + r) % n
            img[np.ix_(yy, xx)] = color


def _save(img, path, blur=0.6):
    Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(blur)).save(path)
    return path


def make_checker(path, n=1024, seed=0):
    """Black and white 12 in VCT in a checkerboard, as in many school hallways."""
    rng = np.random.default_rng(seed)
    t = n // TILES_PER_TEX
    img = np.empty((n, n, 3), np.float32)
    for i in range(TILES_PER_TEX):
        for j in range(TILES_PER_TEX):
            base = np.array([226, 223, 214.0]) if (i + j) % 2 == 0 else np.array([34, 34, 37.0])
            img[i * t:(i + 1) * t, j * t:(j + 1) * t] = base + rng.normal(0, 2.0)
    img += 3.0 * periodic_noise(n, 24, rng)[..., None]
    light = img.mean(axis=2) > 128
    for color, cnt in (((150, 148, 140), 6000), ((70, 70, 72), 3000), ((245, 243, 238), 3000)):
        ys, xs = rng.integers(0, n, cnt), rng.integers(0, n, cnt)
        keep = light[ys, xs] if color[0] < 128 else ~light[ys, xs]
        img[ys[keep], xs[keep]] = color
    for k in range(TILES_PER_TEX):
        p = k * t
        img[max(0, p - 1):p + 1, :] *= 0.85
        img[:, max(0, p - 1):p + 1] *= 0.85
    return _save(img, path, 0.7)


def make_concrete(path, n=1024, seed=1):
    """Sealed concrete: mottled gray, fine aggregate, a few darker patches."""
    rng = np.random.default_rng(seed)
    g = 150 + 9 * periodic_noise(n, 60, rng) + 5 * periodic_noise(n, 12, rng) + 3 * rng.normal(0, 1, (n, n))
    g -= 12 * np.clip(periodic_noise(n, 120, rng) - 1.2, 0, None)      # stains
    img = np.stack([g, g * 0.985, g * 0.95], axis=2).astype(np.float32)
    _flecks(img, rng, (((185, 182, 175), 5000), ((110, 108, 104), 5000)), rmax=1)
    return _save(img, path, 0.7)


def make_wood(path, n=1024, seed=2):
    """Oak strip flooring: 8 planks across (6 in), random butt joints, grain along the plank."""
    rng = np.random.default_rng(seed)
    rows = 8
    w = n // rows
    img = np.empty((n, n, 3), np.float32)
    x = np.arange(n)
    warp = periodic_noise(n, 40, rng)
    for r in range(rows):
        joints = np.sort(rng.integers(0, n, 2))
        seg_id = (x >= joints[0]).astype(int) + (x >= joints[1]).astype(int)
        seg_id[seg_id == 2] = 0                                        # wraps: last piece continues the first
        tones = rng.normal(0, 10, 2)
        freq = rng.uniform(2.5, 3.5)                                   # grain lines across this plank
        for yy in range(r * w, (r + 1) * w):
            v = (yy - r * w) / w
            grain = np.sin(2 * np.pi * (v * freq + 0.6 * warp[yy])) * 0.5 + 0.5
            fine = np.sin(2 * np.pi * (v * 23 + 1.5 * warp[yy, (x * 3) % n])) * 0.5 + 0.5
            base = np.array([172, 122, 76.0]) + tones[seg_id][:, None]
            img[yy] = base * (0.9 + 0.08 * grain[:, None] + 0.05 * fine[:, None])
        img[r * w:r * w + 2] *= 0.6                                    # gap between planks
        for j in joints:
            img[r * w:(r + 1) * w, max(0, j - 1):j + 1] *= 0.65
    return _save(img, path, 0.5)


def make_carpet(path, n=1024, seed=3):
    """Commercial carpet tile, 24 in, laid quarter-turn: loop pile texture, blue-gray with flecks."""
    rng = np.random.default_rng(seed)
    t = n // 2
    img = np.empty((n, n, 3), np.float32)
    for i in range(2):
        for j in range(2):
            pile = periodic_noise(t, 0.8, rng)
            stripes = np.sin(2 * np.pi * np.arange(t) / 6.0)
            stripes = stripes[None, :] if (i + j) % 2 == 0 else stripes[:, None]   # quarter turn
            v = 1 + 0.10 * pile / (pile.std() + 1e-9) + 0.04 * stripes
            img[i * t:(i + 1) * t, j * t:(j + 1) * t] = np.array([74, 84, 98.0]) * v[..., None]
    img *= (1 + 0.04 * periodic_noise(n, 50, rng))[..., None]
    _flecks(img, rng, (((40, 44, 52), 9000), ((120, 128, 140), 6000)), rmax=1)
    for k in range(2):
        img[k * t:k * t + 1, :] *= 0.8
        img[:, k * t:k * t + 1] *= 0.8
    return _save(img, path, 0.4)


def make_asphalt(path, n=1024, seed=4):
    """Asphalt: dark binder with light aggregate."""
    rng = np.random.default_rng(seed)
    g = 58 + 6 * periodic_noise(n, 30, rng) + 6 * rng.normal(0, 1, (n, n))
    img = np.stack([g, g, g * 1.04], axis=2).astype(np.float32)
    _flecks(img, rng, (((128, 126, 122), 16000), ((95, 93, 90), 16000), ((30, 30, 32), 8000)), rmax=2)
    return _save(img, path, 0.6)


MAKERS = {"checker": make_checker, "concrete": make_concrete, "wood": make_wood,
          "carpet": make_carpet, "asphalt": make_asphalt}


def ensure_floor(assets_dir: str, kind: str) -> tuple[str, float]:
    """Make sure the texture exists. Returns (path relative to assets_dir, roughness)."""
    if kind not in KINDS:
        raise ValueError(f"floor must be one of {KINDS}")
    tex_dir = os.path.join(assets_dir, "textures")
    os.makedirs(tex_dir, exist_ok=True)
    if kind == "vct":
        rel = "textures/vct_tile.png"
        if not os.path.exists(os.path.join(assets_dir, rel)):
            make_tile_texture(os.path.join(assets_dir, rel))
    else:
        rel = f"textures/floor_{kind}.png"
        if not os.path.exists(os.path.join(assets_dir, rel)):
            MAKERS[kind](os.path.join(assets_dir, rel))
    return rel, ROUGHNESS[kind]
