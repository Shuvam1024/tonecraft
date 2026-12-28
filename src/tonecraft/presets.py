"""Curated looks, defined analytically in OKLab/OKLCh as pure colour functions.

Each look is a pure function on sRGB colours; :func:`preset_lut` evaluates it on the
identity lattice. Defining looks as code keeps them reviewable, resolution independent and
free of licensing concerns.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from numpy.typing import NDArray

from .color import (
    linear_to_srgb,
    oklab_to_oklch,
    oklab_to_srgb,
    oklch_to_oklab,
    soft_gamut_map,
    srgb_to_linear,
    srgb_to_oklab,
)
from .cube import Lut3D, from_function

FloatArray = NDArray[np.float64]


def _smoothstep(e0: float, e1: float, x: FloatArray) -> FloatArray:
    t = np.clip((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def tone_curve(
    lightness: FloatArray,
    contrast: float,
    pivot: float = 0.5,
    lift: float = 0.0,
    shoulder: float = 1.0,
) -> FloatArray:
    """Monotonic filmic S-curve on OKLab lightness, normalized so 0 -> lift, 1 -> shoulder."""
    g0 = np.tanh(contrast * (0.0 - pivot))
    g1 = np.tanh(contrast * (1.0 - pivot))
    f = (np.tanh(contrast * (np.clip(lightness, 0.0, 1.0) - pivot)) - g0) / (g1 - g0)
    return lift + (shoulder - lift) * f


def _hue_window(h: FloatArray, center: float, width: float) -> FloatArray:
    d = (h - center + 180.0) % 360.0 - 180.0
    return np.exp(-0.5 * (d / width) ** 2)


def _finish(lab: FloatArray) -> FloatArray:
    return np.clip(oklab_to_srgb(soft_gamut_map(lab, knee=0.55)), 0.0, 1.0)


def warm_portra(rgb: FloatArray) -> FloatArray:
    """Soft contrast, lifted shadows, warm highlights, quiet greens and gentle skin."""
    lch = oklab_to_oklch(srgb_to_oklab(rgb))
    lightness, chroma, hue = lch[..., 0], lch[..., 1], lch[..., 2]
    new_l = tone_curve(lightness, 2.2, pivot=0.52, lift=0.045, shoulder=0.975)
    greens = _hue_window(hue, 135.0, 25.0)
    chroma = chroma * (0.92 - 0.18 * greens)
    hue = hue - 10.0 * greens
    lab = oklch_to_oklab(np.stack([new_l, chroma, hue], axis=-1))
    hi = _smoothstep(0.45, 1.0, new_l)
    lo = 1.0 - _smoothstep(0.0, 0.45, new_l)
    lab[..., 1] += 0.008 * hi - 0.002 * lo
    lab[..., 2] += 0.022 * hi + 0.004 * lo
    return _finish(lab)


def night_halation(rgb: FloatArray) -> FloatArray:
    """Teal-cyan shadows, red-orange highlight glow and a punchy, crushed toe."""
    lch = oklab_to_oklch(srgb_to_oklab(rgb))
    lightness, chroma, hue = lch[..., 0], lch[..., 1], lch[..., 2]
    new_l = tone_curve(lightness, 2.8, pivot=0.45, lift=0.01, shoulder=0.965)
    mids = np.exp(-(((new_l - 0.5) / 0.25) ** 2))
    chroma = chroma * (1.0 + 0.15 * mids)
    lab = oklch_to_oklab(np.stack([new_l, chroma, hue], axis=-1))
    hi = _smoothstep(0.55, 1.0, new_l) ** 1.5
    lo = 1.0 - _smoothstep(0.05, 0.6, new_l)
    lab[..., 1] += -0.035 * lo + 0.030 * hi
    lab[..., 2] += -0.022 * lo + 0.026 * hi
    return _finish(lab)


def crisp_velvia(rgb: FloatArray) -> FloatArray:
    """Saturated slide-film look: rich chroma with soft roll-off, deep blues, contrast."""
    lch = oklab_to_oklch(srgb_to_oklab(rgb))
    lightness, chroma, hue = lch[..., 0], lch[..., 1], lch[..., 2]
    new_l = tone_curve(lightness, 2.6, pivot=0.5, lift=0.0, shoulder=1.0)
    c_max = 0.32
    chroma = c_max * np.tanh(1.5 * chroma / c_max)
    blues = _hue_window(hue, 255.0, 22.0)
    greens = _hue_window(hue, 140.0, 25.0)
    new_l = new_l - 0.05 * blues * _smoothstep(0.02, 0.1, chroma)
    chroma = chroma * (1.0 + 0.12 * greens + 0.08 * blues)
    lab = oklch_to_oklab(np.stack([np.clip(new_l, 0, 1), chroma, hue], axis=-1))
    return _finish(lab)


def silver_mono(rgb: FloatArray) -> FloatArray:
    """Panchromatic black-and-white with a red-filter mix and faint cool shadow toning."""
    lin = srgb_to_linear(np.clip(rgb, 0.0, 1.0))
    y = lin @ np.array([0.50, 0.42, 0.08])
    gray = linear_to_srgb(y)[..., None].repeat(3, axis=-1)
    lightness = srgb_to_oklab(gray)[..., 0]
    new_l = tone_curve(lightness, 2.4, pivot=0.5, lift=0.02, shoulder=0.985)
    lo = 1.0 - _smoothstep(0.0, 0.5, new_l)
    a = -0.003 * lo
    b = -0.010 * lo
    lab = np.stack([new_l, a, b], axis=-1)
    return _finish(lab)


def clean_editorial(rgb: FloatArray) -> FloatArray:
    """Bright, clean and neutral: airy midtones, true whites, restrained colour."""
    lch = oklab_to_oklch(srgb_to_oklab(rgb))
    lightness, chroma, hue = lch[..., 0], lch[..., 1], lch[..., 2]
    new_l = tone_curve(lightness, 1.7, pivot=0.42, lift=0.03, shoulder=0.99)
    new_l = new_l + 0.03 * np.sin(np.pi * np.clip(new_l, 0, 1))
    skin = _hue_window(hue, 55.0, 20.0)
    chroma = chroma * (0.86 + 0.08 * skin)
    yellows = _hue_window(hue, 100.0, 20.0)
    chroma = chroma * (1.0 - 0.15 * yellows)
    lab = oklch_to_oklab(np.stack([np.clip(new_l, 0, 1), chroma, hue], axis=-1))
    lo = 1.0 - _smoothstep(0.0, 0.4, new_l)
    lab[..., 2] += -0.004 * lo
    return _finish(lab)


def moody_cinema(rgb: FloatArray) -> FloatArray:
    """Low-key cinema: faded blacks, muted greens, teal shadows and warm skin midtones."""
    lch = oklab_to_oklch(srgb_to_oklab(rgb))
    lightness, chroma, hue = lch[..., 0], lch[..., 1], lch[..., 2]
    new_l = tone_curve(lightness, 2.4, pivot=0.55, lift=0.07, shoulder=0.92)
    greens = _hue_window(hue, 140.0, 30.0)
    skin = _hue_window(hue, 55.0, 22.0)
    chroma = chroma * (0.78 - 0.25 * greens + 0.18 * skin)
    hue = hue + 18.0 * greens
    lab = oklch_to_oklab(np.stack([new_l, chroma, hue], axis=-1))
    lo = 1.0 - _smoothstep(0.05, 0.55, new_l)
    hi = _smoothstep(0.5, 0.95, new_l)
    lab[..., 1] += -0.018 * lo + 0.006 * hi
    lab[..., 2] += -0.016 * lo + 0.012 * hi
    return _finish(lab)


PRESETS: dict[str, Callable[[FloatArray], FloatArray]] = {
    "warm-portra": warm_portra,
    "clean-editorial": clean_editorial,
    "moody-cinema": moody_cinema,
    "crisp-velvia": crisp_velvia,
    "night-halation": night_halation,
    "silver-mono": silver_mono,
}

PRESET_DESCRIPTIONS: dict[str, str] = {
    "warm-portra": "soft contrast, lifted shadows, warm highlights, skin-friendly",
    "clean-editorial": "bright, airy and neutral with true whites and restrained colour",
    "moody-cinema": "faded blacks, muted greens, teal shadows and warm skin",
    "crisp-velvia": "saturated slide film, deep blues, crisp contrast",
    "night-halation": "teal shadows, red-orange highlight glow, punchy toe",
    "silver-mono": "red-filter black and white with cool shadow toning",
}


def preset_lut(name: str, size: int = 33) -> Lut3D:
    """Bake a named preset into a LUT of the given lattice size."""
    try:
        fn = PRESETS[name]
    except KeyError as exc:
        raise ValueError(f"unknown preset {name!r}; choose from {', '.join(PRESETS)}") from exc
    return from_function(fn, size=size, title=name)
