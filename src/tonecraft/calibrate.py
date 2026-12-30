"""One-click auto colour calibration: white balance, exposure, tone and local contrast.

The calibration is split into two halves so it can be reused everywhere:

* :func:`estimate_calibration` measures an image and returns plain, serializable
  :class:`CalibrationParams` (gains, EV, roll-off, lift, local contrast, vibrance) plus the
  measurements that explain them.
* :func:`apply_calibration` applies those parameters to any image (the full-resolution
  original, a preview, or every photo of a shoot).

Every step except local contrast is a per-pixel colour function, so a calibration can also be
exported as part of a 3D LUT. Local contrast is spatial and is therefore applied separately.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy import ndimage

from .color import (
    SRGB_TO_XYZ,
    linear_srgb_to_oklab,
    linear_to_srgb,
    oklab_to_linear_srgb,
    skin_weight,
    srgb_to_linear,
    srgb_to_oklab,
)
from .imageio import downscale

FloatArray = NDArray[np.float64]

#: Rec. 709 / sRGB luminance weights (linear light).
LUMA = np.array([0.2126, 0.7152, 0.0722])
D65_CCT = 6504.0
MIDDLE_GRAY = 0.18
MAX_EV = 1.5
ANALYSIS_PIXELS = 160_000


@dataclass(frozen=True)
class CalibrationParams:
    """Serializable parameters of an auto calibration (all identity when zero / one)."""

    wb_gains: tuple[float, float, float] = (1.0, 1.0, 1.0)
    exposure_ev: float = 0.0
    highlight_knee: float = 1.0
    shadow_lift: float = 0.0
    local_contrast: float = 0.0
    vibrance: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> CalibrationParams:
        g = d.get("wb_gains", (1.0, 1.0, 1.0))
        return cls(
            wb_gains=(float(g[0]), float(g[1]), float(g[2])),
            exposure_ev=float(d.get("exposure_ev", 0.0)),
            highlight_knee=float(d.get("highlight_knee", 1.0)),
            shadow_lift=float(d.get("shadow_lift", 0.0)),
            local_contrast=float(d.get("local_contrast", 0.0)),
            vibrance=float(d.get("vibrance", 0.0)),
        )

    def scaled(self, strength: float) -> CalibrationParams:
        """Interpolate every parameter between identity (0) and full correction (1)."""
        s = float(strength)
        g = np.asarray(self.wb_gains) ** s
        return CalibrationParams(
            wb_gains=(float(g[0]), float(g[1]), float(g[2])),
            exposure_ev=self.exposure_ev * s,
            highlight_knee=1.0 - (1.0 - self.highlight_knee) * min(s, 1.0),
            shadow_lift=self.shadow_lift * s,
            local_contrast=self.local_contrast * s,
            vibrance=self.vibrance * s,
        )


@dataclass(frozen=True)
class CalibrationResult:
    """The corrected image, its parameters and a human-readable audit of what changed."""

    image: FloatArray
    params: CalibrationParams
    report: list[str]
    measurements: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "params": self.params.to_dict(),
            "report": list(self.report),
            "measurements": dict(self.measurements),
        }


# ------------------------------------------------------------------------------ helpers


def _smoothstep(e0: float, e1: float, x: FloatArray) -> FloatArray:
    t = np.clip((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _sample(image: NDArray[np.floating], n: int = ANALYSIS_PIXELS, seed: int = 0) -> FloatArray:
    flat = np.asarray(image, dtype=np.float64).reshape(-1, 3)
    if flat.shape[0] <= n:
        return np.clip(flat, 0.0, 1.0)
    idx = np.random.default_rng(seed).choice(flat.shape[0], n, replace=False)
    return np.clip(flat[idx], 0.0, 1.0)


def luminance(lin: NDArray[np.floating]) -> FloatArray:
    """Linear-light luminance of linear sRGB values."""
    return np.asarray(np.asarray(lin, dtype=np.float64) @ LUMA, dtype=np.float64)


def cct_of_linear_rgb(rgb: NDArray[np.floating]) -> float:
    """Correlated colour temperature (K) of a linear sRGB colour, McCamy's approximation."""
    xyz = SRGB_TO_XYZ @ np.asarray(rgb, dtype=np.float64).reshape(3)
    s = float(xyz.sum())
    if s <= 0:
        return D65_CCT
    x, y = xyz[0] / s, xyz[1] / s
    n = (x - 0.3320) / (0.1858 - y)
    cct = 449.0 * n**3 + 3525.0 * n**2 + 6823.3 * n + 5520.33
    return float(np.clip(cct, 1500.0, 25000.0))


def illuminant_tint(rgb: NDArray[np.floating]) -> float:
    """OKLab green(-)/magenta(+) component of a normalized illuminant colour."""
    e = np.asarray(rgb, dtype=np.float64).reshape(3)
    e = e / max(float(luminance(e)), 1e-9) * 0.5
    return float(linear_srgb_to_oklab(e)[1])


def estimate_illuminant(
    image: NDArray[np.floating], p: float = 6.0, seed: int = 0
) -> tuple[FloatArray, dict[str, float]]:
    """Estimate the scene illuminant (linear RGB, mean 1) from an sRGB image.

    Combines Shades-of-Gray (Minkowski p-norm) over well-exposed, non-skin pixels with a
    neutral-highlight estimate (the brightest low-chroma pixels), in log space. Skin and
    clipped pixels are excluded because they are not grey-world evidence.
    """
    lin = srgb_to_linear(_sample(image, seed=seed))
    y = luminance(lin)
    lab = linear_srgb_to_oklab(lin)
    skin = skin_weight(lab)
    valid = (lin.max(axis=1) < 0.97) & (y > 0.01)
    w = (1.0 - skin) * valid
    if w.sum() < 50:
        w = np.ones_like(y)
    sog = (np.sum(w[:, None] * lin**p, axis=0) / max(float(w.sum()), 1e-9)) ** (1.0 / p)

    chroma = np.hypot(lab[:, 1], lab[:, 2])
    cand = valid & (chroma < np.quantile(chroma[valid], 0.4)) if valid.any() else valid
    if cand.sum() >= 50:
        thr = np.quantile(y[cand], 0.8)
        sel = cand & (y >= thr)
        nh = lin[sel].mean(axis=0)
        est = np.exp(0.5 * np.log(np.maximum(sog, 1e-6)) + 0.5 * np.log(np.maximum(nh, 1e-6)))
    else:
        est = sog
    est = np.maximum(est, 1e-6)
    est = est / est.mean()
    info = {
        "skin_fraction": float(np.mean(skin > 0.5)),
        "cct": cct_of_linear_rgb(est),
        "tint": illuminant_tint(est),
    }
    return est, info


def warm_scene_score(image: NDArray[np.floating], seed: int = 0) -> float:
    """0..1 likelihood that warmth is intentional (golden hour, candle light, sunsets)."""
    lab = linear_srgb_to_oklab(srgb_to_linear(_sample(image, 40_000, seed)))
    chroma = np.hypot(lab[:, 1], lab[:, 2])
    hue = np.degrees(np.arctan2(lab[:, 2], lab[:, 1])) % 360.0
    warm = (hue > 30.0) & (hue < 110.0) & (chroma > 0.03)
    warm_frac = float(np.mean(warm))
    bright_warm = float(np.mean(warm & (lab[:, 0] > 0.7)))
    return float(np.clip(1.6 * warm_frac + 2.5 * bright_warm, 0.0, 1.0))


def mixed_light_score(image: NDArray[np.floating], seed: int = 0) -> float:
    """0..1 evidence of warm key light with cooler fill (the golden-hour signature).

    A camera white-balance error shifts highlights and shadows together, while real
    golden-hour light is warm in the highlights and bluer (skylight) in the shadows. The
    mired gap between the two Shades-of-Gray estimates is nearly invariant to a global cast.
    """
    lin = srgb_to_linear(_sample(image, 60_000, seed))
    y = luminance(lin)
    ok = (lin.max(axis=1) < 0.97) & (y > 0.002)
    if ok.sum() < 100:
        return 0.0
    hi = ok & (y >= np.quantile(y[ok], 0.7))
    lo = ok & (y <= np.quantile(y[ok], 0.4))
    e_hi = np.mean(lin[hi] ** 6, axis=0) ** (1 / 6)
    e_lo = np.mean(lin[lo] ** 6, axis=0) ** (1 / 6)
    gap = 1e6 / cct_of_linear_rgb(e_hi) - 1e6 / cct_of_linear_rgb(e_lo)
    return float(np.clip((gap - 45.0) / 60.0, 0.0, 1.0))


def skin_regions(image: NDArray[np.floating]) -> tuple[float, float]:
    """(fraction of confident skin pixels, area fraction of the largest skin region).

    Colour alone confuses skin with warm sand, wood or sunset light; requiring a coherent
    region (morphological opening + connected components) separates faces and bodies from
    scattered warm pixels.
    """
    small = downscale(np.clip(np.asarray(image, dtype=np.float32), 0.0, 1.0), 256)
    w = skin_weight(srgb_to_oklab(small))
    frac = float(np.mean(w > 0.85))
    mask = ndimage.binary_opening(w > 0.6, iterations=2)
    labels, n = ndimage.label(mask)
    largest = int(np.max(np.bincount(labels.ravel())[1:])) if n else 0
    return frac, largest / mask.size


# ------------------------------------------------------------------------------ apply


def apply_color(image: NDArray[np.floating], params: CalibrationParams) -> FloatArray:
    """Per-pixel half of the calibration (WB, exposure, roll-off, lift, vibrance).

    Works on any ``(..., 3)`` sRGB array, so it can be baked into a LUT.
    """
    rgb = np.clip(np.asarray(image, dtype=np.float64), 0.0, 1.0)
    lin = srgb_to_linear(rgb) * np.asarray(params.wb_gains)
    lin = lin * 2.0**params.exposure_ev
    y = luminance(lin)
    if params.highlight_knee < 1.0:
        k = params.highlight_knee
        span = 1.0 - k
        y_new = np.where(y > k, k + span * np.tanh((y - k) / span), y)
        lin = lin * (y_new / np.maximum(y, 1e-9))[..., None]
        # desaturate toward white where channels still exceed 1 instead of hard clipping
        over = np.clip(lin.max(axis=-1) - 1.0, 0.0, None)
        lin = lin + (y_new[..., None] - lin) * np.clip(over / (over + 0.25), 0, 1)[..., None]
    lab = linear_srgb_to_oklab(np.clip(lin, 0.0, None))
    if params.shadow_lift:
        lum = np.clip(lab[..., 0], 0.0, 1.0)
        bump = lum * (1.0 - np.clip(lum / 0.55, 0.0, 1.0)) ** 2
        lab[..., 0] = lum + params.shadow_lift * bump
    if params.vibrance:
        chroma = np.hypot(lab[..., 1], lab[..., 2])
        protect = 1.0 - 0.8 * skin_weight(lab)
        boost = 1.0 + params.vibrance * protect * np.exp(-chroma / 0.08)
        lab[..., 1] *= boost
        lab[..., 2] *= boost
    out = linear_to_srgb(np.clip(oklab_to_linear_srgb(lab), 0.0, 1.0))
    return np.clip(out, 0.0, 1.0)


def _bilinear_rows(
    coarse: FloatArray, rows: slice, out_shape: tuple[int, int], zoom_shape: tuple[int, int]
) -> FloatArray:
    """Rows ``rows`` of ``ndimage.zoom(coarse, zoom, order=1)`` computed without the full image.

    ``zoom_shape`` is the shape ``ndimage.zoom`` produces; scipy maps output index ``i`` to
    input coordinate ``i * (n_in - 1) / (n_out - 1)`` (align-corners linear interpolation).
    """
    out_w = out_shape[1]
    zh, zw = zoom_shape
    ch, cw = coarse.shape

    def axis(
        n_in: int, n_out: int, idx: NDArray[np.intp]
    ) -> tuple[NDArray[np.intp], NDArray[np.intp], FloatArray]:
        if n_in == 1 or n_out == 1:
            return np.zeros_like(idx), np.zeros_like(idx), np.zeros(idx.shape, dtype=np.float64)
        c = idx.astype(np.float64) * (n_in - 1) / (n_out - 1)
        c = np.clip(c, 0.0, n_in - 1)
        i0 = np.minimum(np.floor(c).astype(np.intp), n_in - 2) if n_in > 1 else np.zeros_like(idx)
        return i0, i0 + 1, c - i0

    y0, y1, fy = axis(ch, zh, np.arange(rows.start, rows.stop, dtype=np.intp))
    x0, x1, fx = axis(cw, zw, np.arange(out_w, dtype=np.intp))
    fy = fy[:, None]
    fx = fx[None, :]
    top = coarse[y0][:, x0] * (1.0 - fx) + coarse[y0][:, x1] * fx
    bot = coarse[y1][:, x0] * (1.0 - fx) + coarse[y1][:, x1] * fx
    return np.asarray(top * (1.0 - fy) + bot * fy, dtype=np.float64)


def apply_local_contrast(
    image: NDArray[np.floating], amount: float, chunk_rows: int = 256
) -> FloatArray:
    """Halo-limited local contrast on perceptual lightness (large-radius unsharp mask).

    Works on ``L = cbrt(Y)`` (OKLab lightness of the pixel's luminance) and rescales linear
    RGB by the luminance ratio, so hue and saturation are preserved and it stays fast on
    large photos.

    The per-pixel work runs in horizontal bands, and the blurred lightness is upsampled one
    band at a time, so peak memory stays a small multiple of the photo instead of growing
    past 10 GB on a 60 MP camera JPEG.
    """
    src = np.asarray(image)
    if amount == 0:
        return np.clip(np.asarray(src, dtype=np.float64), 0.0, 1.0)
    if src.ndim != 3 or src.shape[-1] != 3:
        rgb = np.clip(np.asarray(src, dtype=np.float64), 0.0, 1.0)
        return _local_contrast_full(rgb, amount)
    h, w = src.shape[:2]
    sigma = max(2.0, 0.015 * max(h, w))
    small = max(1, int(sigma // 4))
    if small > 1:
        sub = np.clip(np.asarray(src[::small, ::small], dtype=np.float64), 0.0, 1.0)
        lum_small = np.cbrt(np.maximum(luminance(srgb_to_linear(sub)), 1e-6))
        coarse = ndimage.gaussian_filter(lum_small, sigma=sigma / small, mode="reflect")
        zoom_shape = (
            round(coarse.shape[0] * (h / coarse.shape[0])),
            round(coarse.shape[1] * (w / coarse.shape[1])),
        )
    else:
        full = np.clip(np.asarray(src, dtype=np.float64), 0.0, 1.0)
        lum_full = np.cbrt(np.maximum(luminance(srgb_to_linear(full)), 1e-6))
        blur_full = ndimage.gaussian_filter(lum_full, sigma=sigma, mode="reflect")
        del full, lum_full
    out = np.empty((h, w, 3), dtype=np.float64)
    for start in range(0, h, max(1, chunk_rows)):
        rows = slice(start, min(h, start + max(1, chunk_rows)))
        rgb = np.clip(np.asarray(src[rows], dtype=np.float64), 0.0, 1.0)
        lin = srgb_to_linear(rgb)
        y = np.maximum(luminance(lin), 1e-6)
        lum = np.cbrt(y)
        if small > 1:
            blur = _bilinear_rows(coarse, rows, (h, w), zoom_shape)
            if blur.shape[1] != w or zoom_shape[0] != h:
                raise RuntimeError(f"unexpected upsample shape {zoom_shape} for image {(h, w)}")
        else:
            blur = blur_full[rows]
        detail = np.tanh((lum - blur) / 0.08) * 0.08  # soft-limit to avoid halos
        mid = 1.0 - (2.0 * lum - 1.0) ** 4
        new_l = np.clip(lum + amount * detail * mid, 0.0, 1.0)
        lin *= ((new_l / lum) ** 3)[..., None]
        out[rows] = np.clip(linear_to_srgb(np.clip(lin, 0.0, 1.0)), 0.0, 1.0)
    return out


def _local_contrast_full(rgb: FloatArray, amount: float) -> FloatArray:
    """Whole-array local contrast for non-image ``(..., 3)`` inputs (kept for safety)."""
    lin = srgb_to_linear(rgb)
    y = np.maximum(luminance(lin), 1e-6)
    lum = np.cbrt(y)
    sigma = max(2.0, 0.015 * max(rgb.shape[:2]))
    blur = ndimage.gaussian_filter(lum, sigma=sigma, mode="reflect")
    detail = np.tanh((lum - blur) / 0.08) * 0.08
    mid = 1.0 - (2.0 * lum - 1.0) ** 4
    new_l = np.clip(lum + amount * detail * mid, 0.0, 1.0)
    lin = lin * ((new_l / lum) ** 3)[..., None]
    return np.clip(linear_to_srgb(np.clip(lin, 0.0, 1.0)), 0.0, 1.0)


def apply_calibration(image: NDArray[np.floating], params: CalibrationParams) -> FloatArray:
    """Apply a full calibration (colour + local contrast) to an ``(H, W, 3)`` image."""
    out = apply_color(image, params)
    if params.local_contrast and np.asarray(image).ndim == 3:
        out = apply_local_contrast(out, params.local_contrast)
    return out


# ------------------------------------------------------------------------------ estimate


#: White-balance strength used for a deep blue underwater cast. The full inverse of the
#: estimated illuminant turns the water grey-brown, so only part of it is applied.
UNDERWATER_WB_STRENGTH = 0.7


def _deep_blue_underwater(image: NDArray[np.floating], est: NDArray[np.floating]) -> bool:
    """True when nearly the whole frame is a strong blue, as in a deep underwater photo.

    Water absorbs red light, so a deep underwater photo is blue or purple everywhere and
    its estimated illuminant is far bluer than any daylight. Blue-hour and night scenes
    are blue too, but not in every pixel and not this strongly, so they are not matched.
    The colour-temperature estimate is unreliable here: a strongly blue illuminant lies
    far from the daylight locus and can read as a very low temperature, which makes the
    warm-light guard hold back the correction.
    """
    if float(est[2]) < 2.5 * float(est[0]):
        return False
    lab = srgb_to_oklab(downscale(np.clip(np.asarray(image, dtype=np.float32), 0.0, 1.0), 512))
    b = lab[..., 2]
    return float(np.median(b)) < -0.10 and float(np.mean(b < -0.03)) > 0.95


def _white_balance(
    image: NDArray[np.floating], strength: float, seed: int, warm_guard: bool = True
) -> tuple[FloatArray, dict[str, float], list[str]]:
    est, info = estimate_illuminant(image, seed=seed)
    # Judge intent on the fully neutralized image: a tungsten cast disappears under full
    # correction, while golden-hour light leaves saturated warm highlights behind.
    neutral = apply_cast(_sample(image, 40_000, seed), tuple(1.0 / est))  # type: ignore[arg-type]
    warm = max(warm_scene_score(neutral, seed), mixed_light_score(image, seed))
    cct = info["cct"]
    s = strength
    notes: list[str] = []
    if warm_guard and cct < D65_CCT - 300 and warm > 0.1:
        keep = 0.6 * warm  # golden-hour guard: keep part of an intentional warm cast
        s *= 1.0 - keep
        notes.append(f"kept {round(100 * keep)}% of the warm light (warm scene guard)")
    # skin guard: never push skin out of the skin locus (towards green or grey-blue);
    # find the strongest correction that keeps skin recognisably skin
    s_skin = strength
    frac, blob = skin_regions(image)
    if frac > 0.03 and blob > 0.03:
        lin = srgb_to_linear(_sample(image, 40_000, seed))
        lab0 = linear_srgb_to_oklab(lin)
        sk = skin_weight(lab0) > 0.5
        if sk.sum() > 30:
            ref = 0.6 * float(skin_weight(lab0[sk]).mean())
            for f in (1.0, 0.8, 0.6, 0.45, 0.3, 0.15, 0.0):
                trial = (1.0 / est) ** (strength * f)
                if float(skin_weight(linear_srgb_to_oklab(lin[sk] * trial)).mean()) >= ref:
                    s_skin = strength * f
                    break
    if s_skin < s - 1e-9:
        notes.append("softened white balance to keep skin natural")
    s = min(s, s_skin)
    underwater = _deep_blue_underwater(image, est)
    if underwater:
        # the warm-light guard misreads this blue cast; apply a fixed partial correction
        s = UNDERWATER_WB_STRENGTH * strength
        notes = [n for n in notes if "warm scene guard" not in n]
    gains = (1.0 / est) ** s
    gains = gains / float(luminance(gains))  # luminance-preserving gains
    info["warm_scene"] = warm
    info["wb_strength"] = float(s)
    info["underwater"] = float(underwater)
    info["cct_after"] = cct_of_linear_rgb(est * gains)
    return gains, info, notes


def _highlight_warmth(image: NDArray[np.floating]) -> float:
    """Median OKLab b (blue-/yellow+) of the brightest 5% of pixels."""
    lin = srgb_to_linear(_sample(image, 40_000))
    y = luminance(lin)
    lab = linear_srgb_to_oklab(lin)
    hi = y >= np.quantile(y, 0.95)
    if not np.any(hi):
        return 0.0
    return float(np.median(lab[..., 2][hi]))


def _low_key_backlit_subject(image: NDArray[np.floating]) -> bool:
    """True for a dark, low-key portrait whose subject is lit against a darker background.

    Such photos are dark on purpose. Anchoring them to middle grey lifts the whole frame by
    up to 1.5 EV, which washes out the mood, and cooling the white balance turns a dim,
    near-neutral background blue. A flash photo is different: its subject is bright, so it
    is not matched here.
    """
    small = downscale(np.clip(np.asarray(image, dtype=np.float32), 0.0, 1.0), 512)
    lab = srgb_to_oklab(small)
    lum = lab[..., 0]
    if float(np.median(lum)) >= 0.30:
        return False
    mask = ndimage.binary_opening(skin_weight(lab) > 0.6, iterations=2)
    labels, n = ndimage.label(mask)
    if n == 0:
        return False
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    subject = labels == int(np.argmax(sizes))
    if float(subject.mean()) < 0.01:
        return False
    subject_l = float(np.median(lum[subject]))
    if subject_l >= 0.5:
        return False
    ring = ndimage.binary_dilation(subject, iterations=12) & ~ndimage.binary_dilation(
        subject, iterations=3
    )
    if int(ring.sum()) < 50:
        return False
    surround_l = float(np.median(lum[ring]))
    return subject_l - surround_l >= 0.10 and subject_l / max(surround_l, 1e-3) >= 1.6


def _protect_warm_light(
    image: NDArray[np.floating],
    gains: FloatArray,
    m: dict[str, float],
) -> tuple[FloatArray, str]:
    """Keep firelight and deep sunset colour that the golden-hour guard still neutralizes.

    A very low estimated colour temperature together with yellow highlights is the
    signature of the light source itself (flames, a low sun), not of a white-balance
    mistake. Blue scenes can also estimate a low temperature, but their highlights are
    blue, so they are left alone. Brightening such a scene toward middle grey washes
    the colour out, so positive exposure is capped as well.
    """
    cct = float(m.get("cct", D65_CCT))
    if cct >= 3200.0 or _highlight_warmth(image) <= 0.07:
        return gains, ""
    # The light is kept as shot at every strength, so a partial strength never corrects
    # more than the full strength does.
    note = "kept the warm light of a sunset or fire (warm light protection)"
    return np.ones(3, dtype=np.float64), note


def estimate_calibration(
    image: NDArray[np.floating],
    strength: float = 1.0,
    local_contrast: bool = True,
    seed: int = 0,
    warm_guard: bool = True,
) -> tuple[CalibrationParams, dict[str, float], list[str]]:
    """Measure an image and return calibration parameters, measurements and an audit.

    ``warm_guard`` keeps part of intentional warm light (golden hour, candles, sunsets).
    """
    if not 0.0 <= strength <= 2.0:
        raise ValueError("strength must be in [0, 2]")
    img = np.clip(np.asarray(image, dtype=np.float64), 0.0, 1.0)
    if img.ndim != 3 or img.shape[-1] != 3:
        raise ValueError(f"expected an (H, W, 3) image, got shape {img.shape}")
    gains, m, report = _white_balance(img, strength, seed, warm_guard)
    keep_warm = False
    if warm_guard:
        gains, mood_note = _protect_warm_light(img, gains, m)
        if mood_note:
            keep_warm = True
            # the earlier guards only kept part of the warm light; this one keeps all of it
            report = [n for n in report if "warm scene guard" not in n]
            report.append(mood_note)
            if strength > 0.0:
                m["cct_after"] = float(m["cct"])
                m["warm_light_kept"] = 1.0

    lin = srgb_to_linear(_sample(img, seed=seed)) * gains
    y = luminance(lin)
    key = float(np.exp(np.mean(np.log(y + 1e-4))))
    p99 = float(np.quantile(y, 0.99))
    median = float(np.median(y))
    # zone anchoring: blend the log-average key with the median so a dark backdrop or a
    # few bright lights do not dominate. The highlight-to-anchor ratio is exposure
    # invariant; a large ratio means a low-key scene (night, neon, stage light) whose
    # mood is kept by anchoring it lower than middle grey.
    anchor = float(np.sqrt(key * max(median, 1e-4)))
    ratio = p99 / max(anchor, 1e-4)
    night = ratio > 25.0
    target = MIDDLE_GRAY * float(np.clip((12.0 / ratio) ** 1.5, 0.1, 1.0))
    ev = 0.8 * float(np.log2(target / max(anchor, 1e-4)))
    ev = float(np.clip(ev, -MAX_EV, MAX_EV) * strength)
    # A high-key scene (snow, fog, a bright wedding) is bright on purpose. Pulling it
    # down toward middle grey turns white fog and snow grey, so limit the darkening.
    source_median = float(np.median(luminance(srgb_to_linear(_sample(img, seed=seed)))))
    if source_median >= 0.46 and ev < -0.5:
        ev = -0.5
        high_key = True
    else:
        high_key = False
    if keep_warm and ev > 0.0:
        # lifting a sunset or a fire toward middle grey washes the colour out of the light
        ev = 0.0
    low_key_backlit = False
    if not keep_warm and not night and _low_key_backlit_subject(img):
        low_key_backlit = True
        if ev > 0.5:
            ev = 0.5
        if gains[2] > gains[0]:
            # cooling a dim, warm-lit portrait turns its near-neutral background blue
            gains = np.ones(3, dtype=np.float64)
            m["cct_after"] = float(m["cct"])
            m["low_key_light_kept"] = 1.0
            report = [n for n in report if "warm scene guard" not in n and "skin natural" not in n]

    if abs(ev) < 0.08:
        ev = 0.0
    y_after = y * 2.0**ev
    clip_frac = float(np.mean(y_after > 0.92))
    knee = 1.0
    if clip_frac > 0.003 or float(np.quantile(y_after, 0.995)) > 0.95:
        knee = float(np.clip(0.78 - 2.0 * clip_frac, 0.6, 0.8))
    lab = linear_srgb_to_oklab(np.minimum(lin * 2.0**ev, 1.0))
    lum = lab[:, 0]
    p05 = float(np.quantile(lum, 0.05))
    lift = 0.0
    if p05 < 0.18 and not night:
        lift = float(np.clip((0.18 - p05) * 2.2, 0.0, 0.45) * strength)
    elif night and p05 < 0.08:
        lift = float(0.1 * strength)
    spread = float(np.quantile(lum, 0.95) - p05)
    lc = 0.0
    if local_contrast:
        lc = float((0.45 if spread < 0.5 else 0.25 if spread < 0.7 else 0.12) * min(strength, 1.0))
    chroma = np.hypot(lab[:, 1], lab[:, 2])
    mean_c = float(chroma.mean())
    vib = float(np.clip((0.06 - mean_c) * 6.0, 0.0, 0.25) * min(strength, 1.0))

    params = CalibrationParams(
        wb_gains=(float(gains[0]), float(gains[1]), float(gains[2])),
        exposure_ev=ev,
        highlight_knee=knee,
        shadow_lift=lift,
        local_contrast=lc,
        vibrance=vib,
    )
    m.update(
        {
            "key_before": key,
            "key_after": key * 2.0**ev,
            "clipped_fraction": clip_frac,
            "tonal_range": spread,
            "mean_chroma": mean_c,
            "night_scene": float(night),
            "dynamic_ratio": ratio,
        }
    )
    report = _describe(params, m) + report
    if high_key:
        report.append("limited darkening to keep a high-key scene bright")
    if low_key_backlit:
        report.append("limited brightening to keep a low-key portrait dark")
    return params, m, report


def _describe(p: CalibrationParams, m: dict[str, float]) -> list[str]:
    lines: list[str] = []
    shift = m["cct_after"] - m["cct"]
    if m.get("warm_light_kept"):
        lines.append(f"Left the warm light as shot (~{m['cct']:.0f}K)")
    elif m.get("low_key_light_kept"):
        lines.append(f"Left the light as shot on a low-key portrait (~{m['cct']:.0f}K)")
    elif m.get("underwater"):
        lines.append("Reduced a deep blue underwater cast, keeping the water blue")
    elif abs(shift) >= 150 or abs(m["tint"]) > 0.006:
        kind = "warm" if m["cct"] < D65_CCT else "cool"
        tint = ""
        if abs(m["tint"]) > 0.006:
            tint = " and a green tint" if m["tint"] < 0 else " and a magenta tint"
        lines.append(
            f"Neutralized a {kind} cast{tint}: ~{m['cct']:.0f}K -> ~{m['cct_after']:.0f}K "
            f"({shift:+.0f}K)"
        )
    else:
        lines.append(f"White balance already close to neutral (~{m['cct']:.0f}K)")
    if p.exposure_ev:
        verb = "Brightened" if p.exposure_ev > 0 else "Darkened"
        lines.append(f"{verb} exposure {p.exposure_ev:+.2f} EV (zone-anchored to middle grey)")
    if p.highlight_knee < 1.0:
        lines.append(f"Protected highlights with a soft roll-off from {p.highlight_knee:.2f}")
    if p.shadow_lift:
        lines.append(f"Lifted shadows +{p.shadow_lift:.2f} (blacks stay anchored)")
    if p.local_contrast:
        lines.append(f"Added local contrast {p.local_contrast:.2f} for depth")
    if p.vibrance:
        lines.append(f"Boosted muted colours with vibrance +{p.vibrance:.2f} (skin protected)")
    return lines


def auto_calibrate(
    image: NDArray[np.floating],
    strength: float = 1.0,
    local_contrast: bool = True,
    seed: int = 0,
) -> CalibrationResult:
    """One-click auto calibration: returns the corrected image and an audit summary."""
    params, m, report = estimate_calibration(image, strength, local_contrast, seed)
    out = apply_calibration(image, params)
    return CalibrationResult(image=out, params=params, report=report, measurements=m)


def apply_cast(
    image: NDArray[np.floating], gains: tuple[float, float, float], ev: float = 0.0
) -> FloatArray:
    """Simulate a camera white-balance error and exposure error (for tests and demos)."""
    lin = srgb_to_linear(np.clip(np.asarray(image, dtype=np.float64), 0, 1))
    lin = lin * np.asarray(gains) * 2.0**ev
    return np.clip(linear_to_srgb(np.clip(lin, 0.0, 1.0)), 0.0, 1.0)
