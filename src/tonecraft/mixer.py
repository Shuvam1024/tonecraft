"""Selective OKLCh colour mixer: global tone, colour bands, skin and split toning.

A :class:`Mix` is a small, serializable set of photographer-friendly controls (exposure,
contrast, warmth, tint, vibrance, saturation, per-band hue / chroma / lightness shifts for
skin, reds, oranges, yellows, greens, aquas, blues, purples and magentas, and split toning).
It is a pure per-pixel colour function, so the same mix grades a photo, a preview, a whole
shoot, or bakes into a ``.cube`` LUT.

Bands are soft Gaussian windows on OKLCh hue, gated by chroma so neutrals never pick up a
band shift; the skin band uses the shared skin-locus weight from :mod:`tonecraft.color`.
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields, replace
from typing import Any

import numpy as np
from numpy.typing import NDArray

from .color import (
    linear_srgb_to_oklab,
    linear_to_srgb,
    oklab_to_linear_srgb,
    oklab_to_oklch,
    oklch_to_oklab,
    skin_weight,
    soft_gamut_map,
    srgb_to_linear,
)

FloatArray = NDArray[np.float64]

#: Band centres (OKLCh hue, degrees) and half-widths.
BANDS: dict[str, tuple[float, float]] = {
    "reds": (25.0, 18.0),
    "oranges": (60.0, 18.0),
    "yellows": (100.0, 20.0),
    "greens": (140.0, 26.0),
    "aquas": (195.0, 22.0),
    "blues": (255.0, 24.0),
    "purples": (300.0, 20.0),
    "magentas": (340.0, 18.0),
}
BAND_NAMES: tuple[str, ...] = ("skin", *BANDS)


@dataclass(frozen=True)
class BandShift:
    """Hue rotation (degrees), chroma scale (1 = unchanged) and lightness offset."""

    hue: float = 0.0
    chroma: float = 1.0
    lightness: float = 0.0

    def is_identity(self) -> bool:
        return self.hue == 0.0 and self.chroma == 1.0 and self.lightness == 0.0


@dataclass(frozen=True)
class SplitTone:
    """Hue (degrees) and amount (0..1) for shadows and highlights, plus balance (-1..1)."""

    shadow_hue: float = 220.0
    shadow_amount: float = 0.0
    highlight_hue: float = 60.0
    highlight_amount: float = 0.0
    balance: float = 0.0


@dataclass(frozen=True)
class Mix:
    """Photographer-facing colour controls; all defaults are identity."""

    exposure: float = 0.0  # EV
    contrast: float = 0.0  # -1..1
    warmth: float = 0.0  # -1 (cool) .. 1 (warm)
    tint: float = 0.0  # -1 (green) .. 1 (magenta)
    vibrance: float = 0.0  # -1..1, protects skin and saturated colours
    saturation: float = 0.0  # -1..1
    skin_protect: float = 0.0  # 0..1, holds skin hue and chroma against everything above
    bands: dict[str, BandShift] = field(default_factory=dict)
    split: SplitTone = field(default_factory=SplitTone)

    def __post_init__(self) -> None:
        unknown = set(self.bands) - set(BAND_NAMES)
        if unknown:
            raise ValueError(f"unknown band(s) {sorted(unknown)}; choose from {BAND_NAMES}")
        if not 0.0 <= self.skin_protect <= 1.0:
            raise ValueError("skin_protect must be in [0, 1]")

    def is_identity(self) -> bool:
        scalars = (
            self.exposure,
            self.contrast,
            self.warmth,
            self.tint,
            self.vibrance,
            self.saturation,
        )
        no_split = self.split.shadow_amount == 0 and self.split.highlight_amount == 0
        no_bands = all(b.is_identity() for b in self.bands.values())
        return all(v == 0 for v in scalars) and no_split and no_bands

    # ------------------------------------------------------------------ serialization
    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            f.name: getattr(self, f.name) for f in fields(self) if f.name not in {"bands", "split"}
        }
        d["bands"] = {k: vars(v).copy() for k, v in self.bands.items() if not v.is_identity()}
        d["split"] = vars(self.split).copy()
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any] | None) -> Mix:
        if not d:
            return cls()
        scalars = {
            k: float(d[k])
            for k in (
                "exposure",
                "contrast",
                "warmth",
                "tint",
                "vibrance",
                "saturation",
                "skin_protect",
            )
            if k in d and d[k] is not None
        }
        bands = {
            str(k): BandShift(**{kk: float(vv) for kk, vv in v.items()})
            for k, v in (d.get("bands") or {}).items()
        }
        split = SplitTone(**{k: float(v) for k, v in (d.get("split") or {}).items()})
        return cls(**scalars, bands=bands, split=split)

    def with_band(self, name: str, **kw: float) -> Mix:
        bands = dict(self.bands)
        bands[name] = replace(bands.get(name, BandShift()), **kw)
        return replace(self, bands=bands)

    # ------------------------------------------------------------------ evaluation
    def __call__(self, rgb: NDArray[np.floating]) -> FloatArray:
        return apply_mix(rgb, self)


def _smoothstep(e0: float, e1: float, x: FloatArray) -> FloatArray:
    t = np.clip((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _hue_window(h: FloatArray, center: float, width: float) -> FloatArray:
    d = (h - center + 180.0) % 360.0 - 180.0
    return np.exp(-0.5 * (d / width) ** 2)


def _wb_gains(warmth: float, tint: float) -> FloatArray:
    """Luminance-preserving white-balance gains along the amber-blue and green-magenta axes."""
    g = np.exp(np.array([0.22 * warmth + 0.06 * tint, -0.12 * tint, -0.30 * warmth + 0.06 * tint]))
    return g / float(g @ np.array([0.2126, 0.7152, 0.0722]))


def apply_mix(rgb: NDArray[np.floating], mix: Mix) -> FloatArray:
    """Apply a :class:`Mix` to any ``(..., 3)`` sRGB array (clipped to [0, 1])."""
    src = np.clip(np.asarray(rgb, dtype=np.float64), 0.0, 1.0)
    if mix.is_identity():
        return src.copy()
    lin = srgb_to_linear(src)
    if mix.warmth or mix.tint:
        lin = lin * _wb_gains(mix.warmth, mix.tint)
    if mix.exposure:
        lin = lin * 2.0**mix.exposure
        y = lin @ np.array([0.2126, 0.7152, 0.0722])
        k = 0.8
        y_new = np.where(y > k, k + (1 - k) * np.tanh((y - k) / (1 - k)), y)
        lin = lin * (y_new / np.maximum(y, 1e-9))[..., None]
    lab0 = linear_srgb_to_oklab(srgb_to_linear(src))
    lab = linear_srgb_to_oklab(np.clip(lin, 0.0, None))
    lch = oklab_to_oklch(lab)
    lum, chroma, hue = lch[..., 0], lch[..., 1], lch[..., 2]

    if mix.contrast:
        c = 1.0 + 2.5 * abs(mix.contrast)
        t = np.clip(lum, 0.0, 1.0)
        s_curve = 0.5 + np.tanh(c * (t - 0.5)) / (2 * np.tanh(c * 0.5))
        inv = 0.5 + np.arctanh(np.clip((t - 0.5) * 2 * np.tanh(c * 0.5), -0.999, 0.999)) / c
        lum = s_curve if mix.contrast > 0 else inv
    if mix.saturation:
        chroma = chroma * (1.0 + mix.saturation)
    if mix.vibrance:
        sk = skin_weight(lab)
        weight = np.exp(-chroma / 0.09) * (1.0 - 0.7 * sk)
        chroma = chroma * (1.0 + mix.vibrance * weight)

    gate = _smoothstep(0.015, 0.05, chroma)
    for name, b in mix.bands.items():
        if b.is_identity():
            continue
        if name == "skin":
            w = skin_weight(lab)
        else:
            centre, width = BANDS[name]
            w = _hue_window(hue, centre, width) * gate
        hue = hue + b.hue * w
        chroma = chroma * (1.0 + (b.chroma - 1.0) * w)
        lum = lum + b.lightness * w

    out = oklch_to_oklab(np.stack([np.clip(lum, 0.0, 1.0), np.maximum(chroma, 0.0), hue], -1))
    sp = mix.split
    if sp.shadow_amount or sp.highlight_amount:
        pivot = 0.5 + 0.25 * sp.balance
        lo = 1.0 - _smoothstep(0.0, pivot + 0.1, out[..., 0])
        hi = _smoothstep(pivot - 0.1, 1.0, out[..., 0])
        for amt, h, w in (
            (sp.shadow_amount, sp.shadow_hue, lo),
            (sp.highlight_amount, sp.highlight_hue, hi),
        ):
            if amt:
                r = np.radians(h)
                out[..., 1] += 0.05 * amt * w * np.cos(r)
                out[..., 2] += 0.05 * amt * w * np.sin(r)
    if mix.skin_protect:
        sk = mix.skin_protect * skin_weight(lab0)[..., None]
        held = np.concatenate([out[..., :1], lab0[..., 1:]], axis=-1)
        out = out + sk * (held - out)
    out = soft_gamut_map(out, knee=0.6)
    return np.clip(linear_to_srgb(np.clip(oklab_to_linear_srgb(out), 0.0, 1.0)), 0.0, 1.0)
