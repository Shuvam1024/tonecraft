"""Shoot-wide colour consistency: one cohesive look across a whole folder of photos.

Camera auto white balance and auto exposure drift from frame to frame, so a set of photos
from one shoot rarely matches. :func:`harmonize_shoot` measures every frame (illuminant,
exposure anchor, OKLab tone quantiles and median chroma), picks a target (a hero anchor
photo, or the robust consensus of the whole shoot, optionally neutralized) and computes a
per-photo :class:`ShotCorrection`: luminance-preserving white-balance gains, an exposure
offset, a gentle monotone tone curve and a chroma scale. All four are per-pixel colour
operations, so a correction can also be baked into a LUT.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.interpolate import PchipInterpolator

from .calibrate import (
    MIDDLE_GRAY,
    _highlight_warmth,
    _sample,
    cct_of_linear_rgb,
    estimate_illuminant,
    luminance,
)
from .color import linear_srgb_to_oklab, linear_to_srgb, oklab_to_linear_srgb, srgb_to_linear

FloatArray = NDArray[np.float64]
QUANTILES = (0.02, 0.25, 0.5, 0.75, 0.98)


@dataclass(frozen=True)
class ShotStats:
    """What a photo looks like, measured in an exposure- and size-independent way."""

    illuminant: FloatArray
    anchor: float
    l_quantiles: FloatArray
    chroma_median: float

    @property
    def cct(self) -> float:
        return cct_of_linear_rgb(self.illuminant)

    @property
    def cast_ab(self) -> FloatArray:
        e = self.illuminant / max(float(luminance(self.illuminant)), 1e-9) * 0.5
        return np.asarray(linear_srgb_to_oklab(e)[1:], dtype=np.float64)


def measure_shot(image: NDArray[np.floating], seed: int = 0) -> ShotStats:
    """Measure one photo's illuminant, exposure anchor, tone quantiles and chroma."""
    est, _ = estimate_illuminant(image, seed=seed)
    lin = srgb_to_linear(_sample(image, 60_000, seed))
    y = luminance(lin)
    key = float(np.exp(np.mean(np.log(y + 1e-4))))
    anchor = float(np.sqrt(key * max(float(np.median(y)), 1e-4)))
    lab = linear_srgb_to_oklab(lin)
    return ShotStats(
        illuminant=est,
        anchor=anchor,
        l_quantiles=np.quantile(lab[:, 0], QUANTILES),
        chroma_median=float(np.median(np.hypot(lab[:, 1], lab[:, 2]))),
    )


@dataclass(frozen=True)
class ShotCorrection:
    """Per-photo correction: WB gains, exposure, tone curve knots and chroma scale."""

    wb_gains: tuple[float, float, float] = (1.0, 1.0, 1.0)
    exposure_ev: float = 0.0
    tone_in: tuple[float, ...] = (0.0, 1.0)
    tone_out: tuple[float, ...] = (0.0, 1.0)
    chroma_scale: float = 1.0
    cct_shift: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "wb_gains": list(self.wb_gains),
            "exposure_ev": self.exposure_ev,
            "tone_in": list(self.tone_in),
            "tone_out": list(self.tone_out),
            "chroma_scale": self.chroma_scale,
            "cct_shift": self.cct_shift,
        }

    def describe(self) -> str:
        parts = []
        if abs(self.cct_shift) >= 100:
            parts.append(
                f"{abs(self.cct_shift):.0f}K {'warmer' if self.cct_shift < 0 else 'cooler'}"
            )
        if abs(self.exposure_ev) >= 0.05:
            parts.append(f"{self.exposure_ev:+.2f} EV")
        if abs(self.chroma_scale - 1.0) >= 0.03:
            parts.append(f"saturation x{self.chroma_scale:.2f}")
        return ", ".join(parts) if parts else "already consistent"

    def is_identity(self) -> bool:
        return self == ShotCorrection(cct_shift=self.cct_shift)

    def __call__(self, rgb: NDArray[np.floating]) -> FloatArray:
        """Apply the correction to any ``(..., 3)`` sRGB array (LUT-bakeable)."""
        if self.is_identity():
            return np.clip(np.asarray(rgb, dtype=np.float64), 0.0, 1.0)
        lin = srgb_to_linear(np.clip(np.asarray(rgb, dtype=np.float64), 0.0, 1.0))
        lin = lin * np.asarray(self.wb_gains) * 2.0**self.exposure_ev
        y = luminance(lin)
        # soft shoulder so brightening never hard-clips highlights
        k = 0.8
        y_new = np.where(y > k, k + (1 - k) * np.tanh((y - k) / (1 - k)), y)
        lin = lin * (y_new / np.maximum(y, 1e-9))[..., None]
        lab = linear_srgb_to_oklab(np.clip(lin, 0.0, None))
        curve = PchipInterpolator(np.asarray(self.tone_in), np.asarray(self.tone_out))
        lab[..., 0] = np.clip(curve(np.clip(lab[..., 0], 0.0, 1.0)), 0.0, 1.0)
        lab[..., 1:] *= self.chroma_scale
        out = linear_to_srgb(np.clip(oklab_to_linear_srgb(lab), 0.0, 1.0))
        return np.clip(out, 0.0, 1.0)


@dataclass(frozen=True)
class ShootResult:
    """Harmonized images plus per-photo corrections and before/after consistency."""

    images: list[FloatArray]
    corrections: list[ShotCorrection]
    spread_before: dict[str, float]
    spread_after: dict[str, float]
    anchor_index: int | None
    report: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "anchor_index": self.anchor_index,
            "spread_before": self.spread_before,
            "spread_after": self.spread_after,
            "corrections": [c.to_dict() for c in self.corrections],
            "report": self.report,
        }


def shoot_spread(stats: Sequence[ShotStats]) -> dict[str, float]:
    """How inconsistent a set of photos is (0 = identical colour and exposure)."""
    ab = np.array([s.cast_ab for s in stats])
    cast = float(np.sqrt(np.mean(np.sum((ab - ab.mean(axis=0)) ** 2, axis=1))))
    ev = np.log2(np.array([s.anchor for s in stats]))
    cct = np.array([s.cct for s in stats])
    mid = np.array([s.l_quantiles[2] for s in stats])
    return {
        "wb_cast_rms": 100.0 * cast,
        "cct_std_k": float(cct.std()),
        "exposure_std_ev": float(ev.std()),
        "midtone_std": float(mid.std()),
    }


def _target(
    stats: Sequence[ShotStats], anchor: ShotStats | None, neutral: bool
) -> tuple[FloatArray, float, FloatArray, float]:
    if anchor is not None:
        e = anchor.illuminant
        a, lq, c = anchor.anchor, anchor.l_quantiles, anchor.chroma_median
    else:
        logs = np.log(np.array([s.illuminant for s in stats]))
        e = np.exp(np.median(logs, axis=0))
        a = float(np.exp(np.median(np.log([s.anchor for s in stats]))))
        lq = np.median(np.array([s.l_quantiles for s in stats]), axis=0)
        c = float(np.median([s.chroma_median for s in stats]))
    if neutral:
        e = np.ones(3)
        a = MIDDLE_GRAY * float(np.clip(a / MIDDLE_GRAY, 0.5, 1.0)) if a < MIDDLE_GRAY else a
    return np.asarray(e / e.mean()), a, np.asarray(lq), c


def plan_correction(
    stats: ShotStats,
    target_e: FloatArray,
    target_anchor: float,
    target_lq: FloatArray,
    target_chroma: float,
    strength: float = 1.0,
    tone_strength: float = 0.6,
) -> ShotCorrection:
    """The correction that moves one measured photo towards the shoot target."""
    if strength == 0:
        return ShotCorrection()
    gains = (target_e / stats.illuminant) ** strength
    gains = gains / float(luminance(gains))
    ev = float(np.clip(np.log2(target_anchor / max(stats.anchor, 1e-6)), -2.5, 2.5)) * strength
    # Tone quantiles after WB+EV (approximate: lightness scales with cube-root luminance)
    lq = np.clip(stats.l_quantiles * 2.0 ** (ev / 3.0), 0.0, 1.0)
    w = tone_strength * min(strength, 1.0)
    outq = (1 - w) * lq + w * target_lq
    xs = np.concatenate([[0.0], lq, [1.0]])
    ys = np.concatenate([[0.0], outq, [1.0]])
    order = np.argsort(xs)
    xs, ys = xs[order], ys[order]
    keep = np.concatenate([[True], np.diff(xs) > 1e-3])
    xs, ys = xs[keep], np.maximum.accumulate(ys[keep])
    if xs[-1] < 1.0:
        xs, ys = np.append(xs, 1.0), np.append(ys, 1.0)
    chroma = float(np.clip(target_chroma / max(stats.chroma_median, 1e-4), 0.9, 1.12))
    chroma = chroma ** min(strength, 1.0)
    return ShotCorrection(
        wb_gains=(float(gains[0]), float(gains[1]), float(gains[2])),
        exposure_ev=ev,
        tone_in=tuple(float(x) for x in xs),
        tone_out=tuple(float(y) for y in ys),
        chroma_scale=chroma,
        cct_shift=cct_of_linear_rgb(stats.illuminant * gains) - stats.cct,
    )


#: Highlight warmth (median OKLab b of the brightest 5%) above which a photo is lit by
#: warm golden light rather than by a white-balance mistake.
GOLDEN_HIGHLIGHT_WARMTH = 0.07


def _keep_golden_light(
    warmth: float, typical_warmth: float, correction: ShotCorrection
) -> ShotCorrection:
    """Do not cool or desaturate a photo whose highlights are warm golden light.

    Matching a shoot pulls every frame toward one white balance. When one frame is lit by
    low golden sun and the others are not, that pull removes the golden light. Such a
    frame keeps its own white balance and saturation; its exposure and tone still move
    toward the shoot.
    """
    g = correction.wb_gains
    cooling = g[2] > g[0] + 0.01
    # A shoot that is warm throughout (tungsten rooms, warm portraits) is matched as
    # usual; only a frame that is much warmer than the rest of its shoot is kept.
    distinct = warmth - typical_warmth > 0.04
    if not cooling or warmth <= GOLDEN_HIGHLIGHT_WARMTH or not distinct:
        return correction
    return replace(
        correction,
        wb_gains=(1.0, 1.0, 1.0),
        chroma_scale=max(correction.chroma_scale, 1.0),
        cct_shift=0.0,
    )


def harmonize_shoot(
    images: Sequence[NDArray[np.floating]],
    anchor_index: int | None = None,
    anchor_image: NDArray[np.floating] | None = None,
    neutral: bool = False,
    strength: float = 1.0,
    names: Sequence[str] | None = None,
    refine: int = 2,
) -> ShootResult:
    """Make every photo of a shoot share one white balance, exposure and tone.

    Args:
        images: the photos (sRGB float, any sizes).
        anchor_index: index of a hero photo in ``images`` that the others should match.
        anchor_image: an external hero photo to match (alternative to ``anchor_index``).
        neutral: neutralize the shared target's white balance (auto-calibrate the shoot).
        strength: 0 = untouched, 1 = full harmonization.
        names: optional labels for the report.
        refine: closed-loop white-balance / exposure refinement passes.
    """
    if not images:
        raise ValueError("at least one image is required")
    if anchor_index is not None and not 0 <= anchor_index < len(images):
        raise ValueError(f"anchor_index {anchor_index} out of range for {len(images)} images")
    if not 0.0 <= strength <= 1.0:
        raise ValueError("strength must be in [0, 1]")
    stats = [measure_shot(im) for im in images]
    anchor: ShotStats | None = None
    if anchor_image is not None:
        anchor = measure_shot(anchor_image)
    elif anchor_index is not None:
        anchor = stats[anchor_index]
    te, ta, tl, tc = _target(stats, anchor, neutral)
    corrections = [plan_correction(s, te, ta, tl, tc, strength) for s in stats]
    fixed = (
        anchor_index if anchor_index is not None and anchor_image is None and not neutral else None
    )
    if fixed is not None:
        corrections[fixed] = ShotCorrection()
    # The illuminant estimator is content dependent (it excludes skin, clipping, ...), so
    # refine white balance and exposure in closed loop on low-resolution proxies.
    proxies = [_sample(im, 60_000) for im in images]
    for _ in range(refine):
        for i, (c, px) in enumerate(zip(corrections, proxies, strict=True)):
            if i == fixed:
                continue
            m = measure_shot(c(px).reshape(-1, 1, 3))
            extra = (te / m.illuminant) ** strength
            extra = extra / float(luminance(extra))
            g = np.asarray(c.wb_gains) * extra
            dev = float(np.clip(np.log2(ta / max(m.anchor, 1e-6)), -1.0, 1.0)) * strength
            corrections[i] = replace(
                c,
                wb_gains=(float(g[0]), float(g[1]), float(g[2])),
                exposure_ev=c.exposure_ev + dev,
                cct_shift=cct_of_linear_rgb(stats[i].illuminant * g) - stats[i].cct,
            )
    warmth = [_highlight_warmth(im) for im in images]
    typical_warmth = float(np.median(warmth))
    corrections = [
        _keep_golden_light(w, typical_warmth, c) for w, c in zip(warmth, corrections, strict=True)
    ]
    out = [c(np.asarray(im, dtype=np.float64)) for c, im in zip(corrections, images, strict=True)]
    before = shoot_spread(stats)
    after = shoot_spread([measure_shot(im) for im in out]) if len(out) > 1 else before
    labels = list(names) if names is not None else [f"photo {i + 1}" for i in range(len(images))]
    report = [f"{lab}: {c.describe()}" for lab, c in zip(labels, corrections, strict=True)]
    if len(out) > 1:
        report.append(
            f"white-balance spread {before['cct_std_k']:.0f}K -> {after['cct_std_k']:.0f}K, "
            f"exposure spread {before['exposure_std_ev']:.2f} -> {after['exposure_std_ev']:.2f} EV"
        )
    return ShootResult(out, corrections, before, after, anchor_index, report)
