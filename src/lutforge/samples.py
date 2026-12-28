"""Procedural photographic test scenes and reference looks.

Everything is generated from a seed with NumPy/SciPy, so demos, tests and README figures
are reproducible offline and free of copyright concerns. Scenes are composed in linear
light and encoded to sRGB at the end, like a camera render.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from numpy.typing import NDArray
from scipy import ndimage

from .color import (
    _SKIN_LIT_SRGB8,
    COLORCHECKER_SRGB,
    linear_to_srgb,
    oklab_to_srgb,
    srgb_to_linear,
    srgb_to_oklab,
)

FloatArray = NDArray[np.float64]

SCENES: tuple[str, ...] = ("portrait", "colorchecker", "landscape", "neon")
REFERENCES: tuple[str, ...] = ("teal-orange", "moody-forest", "pastel-film")


# --------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------


def _grid(h: int, w: int) -> tuple[FloatArray, FloatArray]:
    y, x = np.mgrid[0:h, 0:w].astype(np.float64)
    return x / max(w - 1, 1), y / max(h - 1, 1)


def _smoothstep(e0: float, e1: float, x: FloatArray) -> FloatArray:
    t = np.clip((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def fractal_noise(
    h: int, w: int, rng: np.random.Generator, scale: float = 8.0, octaves: int = 4
) -> FloatArray:
    """Smooth fractal value noise in roughly [-1, 1]."""
    out = np.zeros((h, w))
    amp, total = 1.0, 0.0
    for o in range(octaves):
        cells = max(2, int(scale * 2**o))
        gh, gw = cells + 2, int(cells * w / max(h, 1)) + 2
        base = rng.uniform(-1.0, 1.0, size=(gh, gw))
        up = ndimage.zoom(base, (h / gh * 1.05, w / gw * 1.05), order=3, mode="reflect")
        out += amp * up[:h, :w]
        total += amp
        amp *= 0.5
    return out / total


def _noise1d(n: int, rng: np.random.Generator, knots: int = 6, octaves: int = 4) -> FloatArray:
    """Smooth 1D fractal noise in roughly [-1, 1] (used for mountain ridgelines)."""
    out = np.zeros(n)
    amp, total = 1.0, 0.0
    for o in range(octaves):
        k = knots * 2**o
        ctrl = rng.uniform(-1.0, 1.0, size=k + 3)
        up = ndimage.zoom(ctrl, (n + 8) / ctrl.size, order=3, mode="reflect")
        out += amp * up[4 : n + 4]
        total += amp
        amp *= 0.45
    return out / total


def _blend(
    base: FloatArray, color: FloatArray | tuple[float, ...], alpha: FloatArray
) -> FloatArray:
    c = np.asarray(color, dtype=np.float64)
    a = alpha[..., None]
    return base * (1.0 - a) + c * a


def _ellipse(
    x: FloatArray, y: FloatArray, cx: float, cy: float, rx: float, ry: float
) -> FloatArray:
    return np.sqrt(((x - cx) / rx) ** 2 + ((y - cy) / ry) ** 2)


def _soft_mask(d: FloatArray, edge: float) -> FloatArray:
    """1 inside (d < 1), smooth falloff of width ``edge`` around the boundary."""
    return 1.0 - _smoothstep(1.0 - edge, 1.0 + edge, d)


def _finish(lin: FloatArray, rng: np.random.Generator, grain: float = 0.004) -> FloatArray:
    lin = np.clip(lin, 0.0, None)
    # Gentle highlight roll-off, like a camera tone curve.
    lin = lin / (1.0 + 0.15 * lin)
    srgb = linear_to_srgb(np.clip(lin, 0.0, 1.0))
    srgb = srgb + rng.normal(0.0, grain, size=srgb.shape)
    return np.clip(srgb, 0.0, 1.0).astype(np.float64)


def _lin(rgb8: tuple[int, int, int]) -> FloatArray:
    return srgb_to_linear(np.asarray(rgb8, dtype=np.float64) / 255.0)


# --------------------------------------------------------------------------------------
# Scenes
# --------------------------------------------------------------------------------------


def portrait(h: int = 400, w: int = 600, seed: int = 0, skin_type: int = 3) -> FloatArray:
    """Golden-hour portrait: lit and shaded skin over warm foliage bokeh."""
    if not 1 <= skin_type <= 6:
        raise ValueError("skin_type must be a Fitzpatrick type in 1..6")
    rng = np.random.default_rng(seed)
    x, y = _grid(h, w)
    aspect = w / h
    xa = x * aspect

    # Background: warm sun upper-left falling into green-teal foliage.
    sun = np.exp(-(((x - 0.12) ** 2) / 0.08 + ((y - 0.1) ** 2) / 0.05))
    bg = _blend(np.zeros((h, w, 3)) + _lin((52, 74, 48)), _lin((214, 170, 104)), 0.55 * (1 - y))
    bg = bg + sun[..., None] * _lin((255, 214, 150)) * 0.9
    leaves = fractal_noise(h, w, rng, scale=5, octaves=3)
    bg = bg * (1.0 + 0.25 * leaves[..., None])

    # Bokeh disks (out-of-focus highlights through leaves).
    bokeh = np.zeros((h, w, 3))
    palette = [(255, 220, 160), (255, 196, 120), (210, 230, 150), (255, 240, 200)]
    for _ in range(38):
        cx, cy = rng.uniform(0, aspect), rng.uniform(0, 0.75)
        r = rng.uniform(0.02, 0.07)
        d = np.sqrt((xa - cx) ** 2 + (y - cy) ** 2) / r
        disk = _soft_mask(d, 0.12) * (0.75 + 0.25 * _smoothstep(0.6, 1.0, d))
        col = _lin(palette[int(rng.integers(len(palette)))])
        bokeh += disk[..., None] * col * rng.uniform(0.15, 0.45)
    img = bg + bokeh

    skin_lit = srgb_to_linear(_SKIN_LIT_SRGB8[skin_type - 1] / 255.0)
    cx = 0.5 * aspect
    # Shoulders / shirt.
    shoulders = _soft_mask(_ellipse(xa, y, cx, 1.08, 0.36 * aspect, 0.3), 0.03)
    shirt = _lin((58, 84, 120)) * (0.55 + 0.45 * (1 - x))[..., None]
    img = _blend(img, np.zeros(3), shoulders * 0.0)
    img = img * (1 - shoulders[..., None]) + shirt * shoulders[..., None]
    # Neck.
    neck = _soft_mask(_ellipse(xa, y, cx, 0.74, 0.055 * aspect, 0.16), 0.08)
    neck_shade = skin_lit * (0.38 + 0.12 * (1 - x))[..., None]
    img = img * (1 - neck[..., None]) + neck_shade * neck[..., None]
    # Hair behind the face.
    hair = _soft_mask(_ellipse(xa, y, cx, 0.4, 0.15 * aspect / aspect * 1.0, 0.25), 0.05)
    hair_col = _lin((48, 32, 24)) * (1.0 + 0.4 * fractal_noise(h, w, rng, 30, 2))[..., None]
    img = img * (1 - hair[..., None]) + hair_col * hair[..., None]

    # Face: ellipsoid shading with key light from the upper left and warm rim light.
    rx, ry = 0.115, 0.2
    nx = (xa - cx) / rx
    ny = (y - 0.45) / ry
    r2 = nx**2 + ny**2
    face = _soft_mask(np.sqrt(r2), 0.04)
    nz = np.sqrt(np.clip(1.0 - r2, 0.0, 1.0))
    light = np.array([-0.55, -0.45, 0.70])
    light = light / np.linalg.norm(light)
    lambert = np.clip(nx * light[0] + ny * light[1] + nz * light[2], 0.0, 1.0)
    rim = np.clip(nx, 0.0, 1.0) ** 6 * (r2 < 1.0)
    shade = 0.30 + 0.85 * lambert
    texture = 1.0 + 0.03 * fractal_noise(h, w, rng, 40, 2)
    face_col = skin_lit * (shade * texture)[..., None]
    face_col = face_col + rim[..., None] * _lin((255, 190, 120)) * 0.35
    # Cheek warmth.
    cheeks = np.exp(-(((nx + 0.45) ** 2 + (ny - 0.2) ** 2) / 0.05)) + np.exp(
        -(((nx - 0.45) ** 2 + (ny - 0.2) ** 2) / 0.05)
    )
    face_col = face_col * (1.0 + 0.08 * cheeks[..., None] * np.array([1.0, -0.4, -0.5]))
    img = img * (1 - face[..., None]) + face_col * face[..., None]
    # Hair fringe on top of the forehead.
    fringe = _soft_mask(_ellipse(xa, y, cx + 0.02, 0.27, 0.13, 0.08), 0.1)
    img = img * (1 - fringe[..., None]) + hair_col * fringe[..., None]

    vignette = 1.0 - 0.35 * (((x - 0.5) ** 2 + (y - 0.5) ** 2) / 0.5)
    return _finish(img * vignette[..., None], rng)


def colorchecker(h: int = 400, w: int = 600, seed: int = 0) -> FloatArray:
    """A ColorChecker 24 card photographed under slightly uneven light."""
    rng = np.random.default_rng(seed)
    x, y = _grid(h, w)
    img = np.zeros((h, w, 3)) + _lin((24, 24, 26))
    light = 1.05 - 0.12 * x - 0.05 * y
    patches = srgb_to_linear(COLORCHECKER_SRGB)
    mx, my = 0.06, 0.08
    cw, ch = (1 - 2 * mx) / 6, (1 - 2 * my) / 4
    gap = 0.12
    for i in range(24):
        row, col = divmod(i, 6)
        x0 = mx + col * cw + gap * cw / 2
        y0 = my + row * ch + gap * ch / 2
        inside = (
            _smoothstep(x0, x0 + 0.003, x)
            * (1 - _smoothstep(x0 + cw * (1 - gap) - 0.003, x0 + cw * (1 - gap), x))
            * _smoothstep(y0, y0 + 0.004, y)
            * (1 - _smoothstep(y0 + ch * (1 - gap) - 0.004, y0 + ch * (1 - gap), y))
        )
        img = img * (1 - inside[..., None]) + patches[i] * inside[..., None]
    img = img * light[..., None]
    return _finish(img, rng, grain=0.003)


def landscape(h: int = 400, w: int = 600, seed: int = 0) -> FloatArray:
    """Sky-to-foliage landscape: gradient sky, sun glow, hazy ridges and a meadow."""
    rng = np.random.default_rng(seed)
    x, y = _grid(h, w)
    horizon = _lin((236, 214, 190))
    zenith = _lin((52, 104, 178))
    t = _smoothstep(0.0, 0.62, y)
    sky = zenith * (1 - t[..., None]) + horizon * t[..., None]
    glow = np.exp(-(((x - 0.72) ** 2) / 0.02 + ((y - 0.42) ** 2) / 0.015))
    sky = sky + glow[..., None] * _lin((255, 200, 130)) * 1.1
    clouds = _smoothstep(0.05, 0.45, fractal_noise(h, w, rng, 3, 5)) * (1 - t) * 0.8
    img = _blend(sky, _lin((250, 236, 222)), clouds)

    cols = np.arange(w) / max(w - 1, 1)
    layers = [
        (0.50, 0.06, _lin((120, 132, 160)), 0.55),
        (0.58, 0.07, _lin((70, 92, 98)), 0.3),
        (0.68, 0.05, _lin((40, 70, 44)), 0.1),
    ]
    for base_y, amp, col, haze in layers:
        ridge = base_y - amp * (0.5 + 0.8 * _noise1d(w, rng))
        ridge = ridge + 0.02 * np.sin(cols * 9.0 + rng.uniform(0, 6))
        mask = _smoothstep(-0.004, 0.004, y - ridge[None, :])
        shade = col * (0.85 + 0.3 * (1 - (y - base_y + amp)))[..., None]
        shade = shade * (1 - haze) + horizon * haze
        img = img * (1 - mask[..., None]) + shade * mask[..., None]

    meadow = _smoothstep(0.74, 0.76, y + 0.02 * np.sin(x * 7.0))
    grass_n = fractal_noise(h, w, rng, 18, 4)
    grass = _lin((74, 120, 40)) * (0.75 + 0.5 * (y - 0.75) / 0.25)[..., None]
    grass = grass * (1.0 + 0.35 * grass_n[..., None])
    flowers = _smoothstep(0.62, 0.75, fractal_noise(h, w, rng, 40, 2)) * meadow
    grass = _blend(grass, _lin((236, 200, 70)), flowers * 0.8)
    img = img * (1 - meadow[..., None]) + grass * meadow[..., None]
    return _finish(img, rng)


def neon(h: int = 400, w: int = 600, seed: int = 0) -> FloatArray:
    """Neon-night street: dark buildings, glowing signs and wet-road reflections."""
    rng = np.random.default_rng(seed)
    x, y = _grid(h, w)
    horizon_y = 0.62
    img = _lin((8, 10, 24)) * (1 - y[..., None]) + _lin((28, 20, 44)) * y[..., None]

    # Buildings with warm and cool lit windows.
    bx = 0.0
    while bx < 1.0:
        bw = rng.uniform(0.08, 0.18)
        top = rng.uniform(0.12, 0.4)
        bmask = (x >= bx) & (x < bx + bw) & (y > top) & (y < horizon_y)
        img[bmask] = _lin((14, 14, 22)) * rng.uniform(0.7, 1.3)
        for wy in np.arange(top + 0.03, horizon_y - 0.04, 0.045):
            for wx in np.arange(bx + 0.012, bx + bw - 0.02, 0.028):
                if rng.uniform() < 0.45:
                    col = _lin((255, 196, 120)) if rng.uniform() < 0.7 else _lin((150, 200, 255))
                    m = (x >= wx) & (x < wx + 0.014) & (y >= wy) & (y < wy + 0.022)
                    img[m] = col * rng.uniform(0.25, 0.7)
        bx += bw + rng.uniform(0.0, 0.02)

    # Neon signs: thin tubes plus wide glow.
    signs = np.zeros((h, w, 3))
    neon_cols = [_lin((255, 40, 170)), _lin((30, 230, 255)), _lin((255, 120, 40))]
    for i, col in enumerate(neon_cols):
        cx, cy = 0.2 + 0.3 * i + rng.uniform(-0.04, 0.04), rng.uniform(0.25, 0.42)
        d = np.abs(_ellipse(x, y, cx, cy, 0.07, 0.05) - 1.0)
        tube = np.exp(-((d / 0.04) ** 2))
        bar = np.exp(-(((y - cy - 0.09) / 0.006) ** 2)) * ((x > cx - 0.07) & (x < cx + 0.07))
        signs += (tube + bar)[..., None] * col * 2.2
    glow = ndimage.gaussian_filter(signs, sigma=(h * 0.03, w * 0.03, 0))
    img = img + signs + glow * 1.6
    lamp = np.exp(-(((x - 0.9) ** 2) / 0.004 + ((y - 0.2) ** 2) / 0.004))
    img = img + lamp[..., None] * _lin((255, 170, 70)) * 2.0

    # Wet road: blurred, streaked, darkened reflection of the upper image.
    road = y > horizon_y
    src_rows = np.clip((2 * horizon_y - y) * (h - 1), 0, h - 1).astype(int)
    refl = img[src_rows, np.arange(w)[None, :]]
    refl = ndimage.gaussian_filter(refl, sigma=(h * 0.02, w * 0.004, 0))
    asphalt = _lin((20, 20, 26)) * (1.0 + 0.4 * fractal_noise(h, w, rng, 50, 2))[..., None]
    wet = 0.45 * (1.0 - _smoothstep(horizon_y, 1.0, y))[..., None]
    img = np.where(road[..., None], asphalt + refl * wet, img)
    return _finish(img, rng, grain=0.006)


SCENE_FUNCS: dict[str, Callable[..., FloatArray]] = {
    "portrait": portrait,
    "colorchecker": colorchecker,
    "landscape": landscape,
    "neon": neon,
}


def scene(name: str, h: int = 400, w: int = 600, seed: int = 0) -> FloatArray:
    """Generate a named scene (one of :data:`SCENES`)."""
    try:
        fn = SCENE_FUNCS[name]
    except KeyError as exc:
        raise ValueError(f"unknown scene {name!r}; choose from {', '.join(SCENES)}") from exc
    return fn(h=h, w=w, seed=seed)


# --------------------------------------------------------------------------------------
# Reference looks (stand-ins for a photographer's inspiration photos)
# --------------------------------------------------------------------------------------


def _grade(
    rgb: FloatArray,
    shadow_ab: tuple[float, float],
    highlight_ab: tuple[float, float],
    contrast: float,
    saturation: float,
    lift: float = 0.0,
) -> FloatArray:
    lab = srgb_to_oklab(rgb)
    lightness = lab[..., 0]
    mid = 0.55
    lightness = mid + (lightness - mid) * contrast
    lightness = lift + (1.0 - lift) * np.clip(lightness, 0.0, 1.0)
    hi = _smoothstep(0.45, 0.9, lightness)[..., None]
    tint = np.asarray(shadow_ab) * (1 - hi) + np.asarray(highlight_ab) * hi
    ab = lab[..., 1:] * saturation + tint
    out = oklab_to_srgb(np.concatenate([lightness[..., None], ab], axis=-1))
    return np.clip(out, 0.0, 1.0)


def reference(name: str, h: int = 400, w: int = 600, seed: int = 1) -> FloatArray:
    """A graded reference photo with a distinctive look (one of :data:`REFERENCES`)."""
    if name == "teal-orange":
        base = landscape(h, w, seed)
        return _grade(base * 0.8, (-0.07, -0.05), (0.035, 0.06), 1.2, 1.0)
    if name == "moody-forest":
        base = landscape(h, w, seed)
        return _grade(base, (-0.03, 0.012), (0.0, 0.02), 0.85, 0.7, lift=0.06)
    if name == "pastel-film":
        base = neon(h, w, seed) * 0.5 + landscape(h, w, seed) * 0.5
        return _grade(base, (0.015, -0.01), (0.025, 0.012), 0.8, 0.75, lift=0.12)
    raise ValueError(f"unknown reference {name!r}; choose from {', '.join(REFERENCES)}")


def calibration_set(h: int = 160, w: int = 240, seed: int = 0) -> list[FloatArray]:
    """The neutral calibration set used by ``--source neutral``: every scene, small."""
    imgs = [scene(name, h, w, seed) for name in SCENES]
    imgs += [portrait(h, w, seed + 1, skin_type=t) for t in (1, 5, 6)]
    return imgs
