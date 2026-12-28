"""Perceptual colour-science core.

Vectorized colour-space transforms between sRGB, linear sRGB, CIE XYZ, CIELAB, LMS,
OKLab and OKLCh, the CIEDE2000 colour difference, and the reference targets used to audit
LUTs (ColorChecker 24 and a Fitzpatrick I-VI skin set).

Every function accepts arrays of shape ``(..., 3)`` and returns float64 arrays of the same
shape unless documented otherwise.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

FloatArray = NDArray[np.float64]

# --------------------------------------------------------------------------------------
# Matrices
# --------------------------------------------------------------------------------------

#: Linear sRGB (D65) to CIE XYZ, IEC 61966-2-1.
SRGB_TO_XYZ: FloatArray = np.array(
    [
        [0.4124564, 0.3575761, 0.1804375],
        [0.2126729, 0.7151522, 0.0721750],
        [0.0193339, 0.1191920, 0.9503041],
    ]
)
XYZ_TO_SRGB: FloatArray = np.linalg.inv(SRGB_TO_XYZ)

#: D65 reference white (Y = 1).
D65_WHITE: FloatArray = SRGB_TO_XYZ @ np.ones(3)

#: OKLab M1: linear sRGB to LMS (Ottosson 2020).
OKLAB_M1: FloatArray = np.array(
    [
        [0.4122214708, 0.5363325363, 0.0514459929],
        [0.2119034982, 0.6806995451, 0.1073969566],
        [0.0883024619, 0.2817188376, 0.6299787005],
    ]
)
#: OKLab M2: non-linear LMS to Lab.
OKLAB_M2: FloatArray = np.array(
    [
        [0.2104542553, 0.7936177850, -0.0040720468],
        [1.9779984951, -2.4285922050, 0.4505937099],
        [0.0259040371, 0.7827717662, -0.8086757660],
    ]
)
OKLAB_M1_INV: FloatArray = np.linalg.inv(OKLAB_M1)
OKLAB_M2_INV: FloatArray = np.linalg.inv(OKLAB_M2)

_LAB_EPS = 216.0 / 24389.0
_LAB_KAPPA = 24389.0 / 27.0


def _as_float(x: ArrayLike) -> FloatArray:
    arr = np.asarray(x, dtype=np.float64)
    if arr.shape[-1:] != (3,):
        raise ValueError(f"expected an array with a trailing dimension of 3, got {arr.shape}")
    return arr


def _apply_matrix(m: FloatArray, x: FloatArray) -> FloatArray:
    return np.asarray(x @ m.T, dtype=np.float64)


# --------------------------------------------------------------------------------------
# sRGB transfer function
# --------------------------------------------------------------------------------------


def srgb_to_linear(rgb: ArrayLike) -> FloatArray:
    """Decode gamma-encoded sRGB to linear light (sign-preserving for negatives)."""
    c = np.asarray(rgb, dtype=np.float64)
    a = np.abs(c)
    lin = np.where(a <= 0.04045, a / 12.92, ((a + 0.055) / 1.055) ** 2.4)
    return np.asarray(np.sign(c) * lin, dtype=np.float64)


def linear_to_srgb(lin: ArrayLike) -> FloatArray:
    """Encode linear light to gamma-encoded sRGB (sign-preserving for negatives)."""
    c = np.asarray(lin, dtype=np.float64)
    a = np.abs(c)
    enc = np.where(a <= 0.0031308, 12.92 * a, 1.055 * np.power(a, 1.0 / 2.4) - 0.055)
    return np.asarray(np.sign(c) * enc, dtype=np.float64)


# --------------------------------------------------------------------------------------
# OKLab / OKLCh
# --------------------------------------------------------------------------------------


def linear_srgb_to_lms(lin: ArrayLike) -> FloatArray:
    """Linear sRGB to OKLab's LMS cone-like space."""
    return _apply_matrix(OKLAB_M1, _as_float(lin))


def linear_srgb_to_oklab(lin: ArrayLike) -> FloatArray:
    """Linear sRGB to OKLab."""
    lms = linear_srgb_to_lms(lin)
    return _apply_matrix(OKLAB_M2, np.cbrt(lms))


def oklab_to_linear_srgb(lab: ArrayLike) -> FloatArray:
    """OKLab to linear sRGB (may be outside [0, 1] for out-of-gamut colours)."""
    lms_ = _apply_matrix(OKLAB_M2_INV, _as_float(lab))
    return _apply_matrix(OKLAB_M1_INV, lms_**3)


def srgb_to_oklab(rgb: ArrayLike) -> FloatArray:
    """Gamma-encoded sRGB to OKLab."""
    return linear_srgb_to_oklab(srgb_to_linear(_as_float(rgb)))


def oklab_to_srgb(lab: ArrayLike) -> FloatArray:
    """OKLab to gamma-encoded sRGB (not clipped)."""
    return linear_to_srgb(oklab_to_linear_srgb(lab))


def oklab_to_oklch(lab: ArrayLike) -> FloatArray:
    """OKLab to OKLCh with hue in degrees in [0, 360)."""
    lab = _as_float(lab)
    c = np.hypot(lab[..., 1], lab[..., 2])
    h = np.degrees(np.arctan2(lab[..., 2], lab[..., 1])) % 360.0
    return np.stack([lab[..., 0], c, h], axis=-1)


def oklch_to_oklab(lch: ArrayLike) -> FloatArray:
    """OKLCh (hue in degrees) to OKLab."""
    lch = _as_float(lch)
    h = np.radians(lch[..., 2])
    return np.stack([lch[..., 0], lch[..., 1] * np.cos(h), lch[..., 1] * np.sin(h)], axis=-1)


# --------------------------------------------------------------------------------------
# CIE XYZ / CIELAB
# --------------------------------------------------------------------------------------


def linear_srgb_to_xyz(lin: ArrayLike) -> FloatArray:
    """Linear sRGB to CIE XYZ (D65, Y of white = 1)."""
    return _apply_matrix(SRGB_TO_XYZ, _as_float(lin))


def xyz_to_linear_srgb(xyz: ArrayLike) -> FloatArray:
    """CIE XYZ (D65) to linear sRGB."""
    return _apply_matrix(XYZ_TO_SRGB, _as_float(xyz))


def xyz_to_lab(xyz: ArrayLike, white: ArrayLike = D65_WHITE) -> FloatArray:
    """CIE XYZ to CIELAB (L in [0, 100])."""
    r = _as_float(xyz) / np.asarray(white, dtype=np.float64)
    f = np.where(r > _LAB_EPS, np.cbrt(r), (_LAB_KAPPA * r + 16.0) / 116.0)
    lightness = 116.0 * f[..., 1] - 16.0
    a = 500.0 * (f[..., 0] - f[..., 1])
    b = 200.0 * (f[..., 1] - f[..., 2])
    return np.stack([lightness, a, b], axis=-1)


def lab_to_xyz(lab: ArrayLike, white: ArrayLike = D65_WHITE) -> FloatArray:
    """CIELAB to CIE XYZ."""
    lab = _as_float(lab)
    fy = (lab[..., 0] + 16.0) / 116.0
    fx = fy + lab[..., 1] / 500.0
    fz = fy - lab[..., 2] / 200.0
    xr = np.where(fx**3 > _LAB_EPS, fx**3, (116.0 * fx - 16.0) / _LAB_KAPPA)
    yr = np.where(lab[..., 0] > _LAB_KAPPA * _LAB_EPS, fy**3, lab[..., 0] / _LAB_KAPPA)
    zr = np.where(fz**3 > _LAB_EPS, fz**3, (116.0 * fz - 16.0) / _LAB_KAPPA)
    return np.stack([xr, yr, zr], axis=-1) * np.asarray(white, dtype=np.float64)


def srgb_to_lab(rgb: ArrayLike) -> FloatArray:
    """Gamma-encoded sRGB to CIELAB (D65)."""
    return xyz_to_lab(linear_srgb_to_xyz(srgb_to_linear(_as_float(rgb))))


def lab_to_srgb(lab: ArrayLike) -> FloatArray:
    """CIELAB (D65) to gamma-encoded sRGB (not clipped)."""
    return linear_to_srgb(xyz_to_linear_srgb(lab_to_xyz(lab)))


def relative_luminance(rgb: ArrayLike) -> FloatArray:
    """Relative luminance Y of gamma-encoded sRGB colours, shape ``(...)``."""
    lin = srgb_to_linear(_as_float(rgb))
    return np.asarray(lin @ SRGB_TO_XYZ[1], dtype=np.float64)


# --------------------------------------------------------------------------------------
# CIEDE2000
# --------------------------------------------------------------------------------------


def delta_e_2000(
    lab1: ArrayLike,
    lab2: ArrayLike,
    k_l: float = 1.0,
    k_c: float = 1.0,
    k_h: float = 1.0,
) -> FloatArray:
    """CIEDE2000 colour difference between CIELAB colours, shape ``(...)``.

    Implements Sharma, Wu & Dalal (2005), including their notes on hue-angle wrap-around
    and zero-chroma colours.
    """
    lab1 = _as_float(lab1)
    lab2 = _as_float(lab2)
    l1, a1, b1 = lab1[..., 0], lab1[..., 1], lab1[..., 2]
    l2, a2, b2 = lab2[..., 0], lab2[..., 1], lab2[..., 2]

    c1 = np.hypot(a1, b1)
    c2 = np.hypot(a2, b2)
    c_bar = (c1 + c2) / 2.0
    c_bar7 = c_bar**7
    g = 0.5 * (1.0 - np.sqrt(c_bar7 / (c_bar7 + 25.0**7)))
    a1p = (1.0 + g) * a1
    a2p = (1.0 + g) * a2
    c1p = np.hypot(a1p, b1)
    c2p = np.hypot(a2p, b2)

    h1p = np.where((a1p == 0) & (b1 == 0), 0.0, np.degrees(np.arctan2(b1, a1p)) % 360.0)
    h2p = np.where((a2p == 0) & (b2 == 0), 0.0, np.degrees(np.arctan2(b2, a2p)) % 360.0)

    d_lp = l2 - l1
    d_cp = c2p - c1p
    chroma_prod = c1p * c2p
    dh = h2p - h1p
    dh = np.where(dh > 180.0, dh - 360.0, dh)
    dh = np.where(dh < -180.0, dh + 360.0, dh)
    dh = np.where(chroma_prod == 0, 0.0, dh)
    d_hp = 2.0 * np.sqrt(chroma_prod) * np.sin(np.radians(dh) / 2.0)

    l_bar_p = (l1 + l2) / 2.0
    c_bar_p = (c1p + c2p) / 2.0
    h_sum = h1p + h2p
    h_bar_p = np.where(
        np.abs(h1p - h2p) <= 180.0,
        h_sum / 2.0,
        np.where(h_sum < 360.0, (h_sum + 360.0) / 2.0, (h_sum - 360.0) / 2.0),
    )
    h_bar_p = np.where(chroma_prod == 0, h_sum, h_bar_p)

    t = (
        1.0
        - 0.17 * np.cos(np.radians(h_bar_p - 30.0))
        + 0.24 * np.cos(np.radians(2.0 * h_bar_p))
        + 0.32 * np.cos(np.radians(3.0 * h_bar_p + 6.0))
        - 0.20 * np.cos(np.radians(4.0 * h_bar_p - 63.0))
    )
    d_theta = 30.0 * np.exp(-(((h_bar_p - 275.0) / 25.0) ** 2))
    c_bar_p7 = c_bar_p**7
    r_c = 2.0 * np.sqrt(c_bar_p7 / (c_bar_p7 + 25.0**7))
    s_l = 1.0 + (0.015 * (l_bar_p - 50.0) ** 2) / np.sqrt(20.0 + (l_bar_p - 50.0) ** 2)
    s_c = 1.0 + 0.045 * c_bar_p
    s_h = 1.0 + 0.015 * c_bar_p * t
    r_t = -np.sin(np.radians(2.0 * d_theta)) * r_c

    tl = d_lp / (k_l * s_l)
    tc = d_cp / (k_c * s_c)
    th = d_hp / (k_h * s_h)
    return np.asarray(np.sqrt(tl**2 + tc**2 + th**2 + r_t * tc * th), dtype=np.float64)


def delta_e_2000_srgb(rgb1: ArrayLike, rgb2: ArrayLike) -> FloatArray:
    """CIEDE2000 between two gamma-encoded sRGB arrays."""
    return delta_e_2000(srgb_to_lab(rgb1), srgb_to_lab(rgb2))


# --------------------------------------------------------------------------------------
# Reference targets
# --------------------------------------------------------------------------------------

#: X-Rite ColorChecker Classic 24 patch names, in reading order.
COLORCHECKER_NAMES: tuple[str, ...] = (
    "dark skin",
    "light skin",
    "blue sky",
    "foliage",
    "blue flower",
    "bluish green",
    "orange",
    "purplish blue",
    "moderate red",
    "purple",
    "yellow green",
    "orange yellow",
    "blue",
    "green",
    "red",
    "yellow",
    "magenta",
    "cyan",
    "white 9.5",
    "neutral 8",
    "neutral 6.5",
    "neutral 5",
    "neutral 3.5",
    "black 2",
)

#: ColorChecker 24 in 8-bit sRGB (D65), X-Rite published values.
COLORCHECKER_SRGB8: NDArray[np.int64] = np.array(
    [
        [115, 82, 68],
        [194, 150, 130],
        [98, 122, 157],
        [87, 108, 67],
        [133, 128, 177],
        [103, 189, 170],
        [214, 126, 44],
        [80, 91, 166],
        [193, 90, 99],
        [94, 60, 108],
        [157, 188, 64],
        [224, 163, 46],
        [56, 61, 150],
        [70, 148, 73],
        [175, 54, 60],
        [231, 199, 31],
        [187, 86, 149],
        [8, 133, 161],
        [243, 243, 242],
        [200, 200, 200],
        [160, 160, 160],
        [122, 122, 121],
        [85, 85, 85],
        [52, 52, 52],
    ],
    dtype=np.int64,
)
COLORCHECKER_SRGB: FloatArray = COLORCHECKER_SRGB8.astype(np.float64) / 255.0

#: Representative lit skin tones for Fitzpatrick types I-VI (8-bit sRGB). These are
#: rendered reference colours for auditing grades, not clinical measurements.
_SKIN_LIT_SRGB8 = np.array(
    [
        [241, 214, 196],
        [229, 190, 162],
        [210, 161, 128],
        [176, 122, 88],
        [124, 82, 56],
        [78, 51, 36],
    ],
    dtype=np.float64,
)
#: Shadow factor applied in linear light to derive the shaded variants.
SKIN_SHADE_FACTOR = 0.45

SKIN_NAMES: tuple[str, ...] = tuple(
    f"Fitzpatrick {t} {kind}"
    for kind in ("lit", "shade")
    for t in ("I", "II", "III", "IV", "V", "VI")
)


def _build_skin_set() -> FloatArray:
    lit = _SKIN_LIT_SRGB8 / 255.0
    shade = linear_to_srgb(srgb_to_linear(lit) * SKIN_SHADE_FACTOR)
    return np.concatenate([lit, shade], axis=0)


#: Fitzpatrick I-VI lit and shaded skin patches in sRGB [0, 1], shape (12, 3).
SKIN_TONES_SRGB: FloatArray = _build_skin_set()

_SKIN_OKLCH = oklab_to_oklch(srgb_to_oklab(SKIN_TONES_SRGB))
#: Mean hue (degrees) of the skin locus in OKLCh.
SKIN_HUE_DEG: float = float(_SKIN_OKLCH[:, 2].mean())
#: Angular spread (degrees) of the skin hue Gaussian.
SKIN_HUE_SIGMA_DEG = 18.0
#: Chroma window of the skin locus (soft logistic edges).
SKIN_CHROMA_RANGE = (0.018, 0.13)


def _logistic(x: FloatArray) -> FloatArray:
    return np.asarray(0.5 * (1.0 + np.tanh(0.5 * x)), dtype=np.float64)


def skin_weight(lab: ArrayLike) -> FloatArray:
    """Smooth skin-likelihood weight in [0, 1] for OKLab colours, shape ``(...)``.

    Product of a Gaussian on OKLCh hue around the skin locus, a soft chroma window (so
    neutrals are not treated as skin) and a soft lightness gate (so near-black and specular
    highlights are not either). Every factor is smooth, so the mask has no hard edges,
    which would otherwise become LUT discontinuities.
    """
    lch = oklab_to_oklch(lab)
    dh = (lch[..., 2] - SKIN_HUE_DEG + 180.0) % 360.0 - 180.0
    hue = np.exp(-0.5 * (dh / SKIN_HUE_SIGMA_DEG) ** 2)
    lo, hi = SKIN_CHROMA_RANGE
    chroma = _logistic((lch[..., 1] - lo) / 0.004) * _logistic((hi - lch[..., 1]) / 0.012)
    light = lch[..., 0]
    gate = _logistic((light - 0.22) / 0.03) * _logistic((0.97 - light) / 0.015)
    return np.asarray(hue * chroma * gate, dtype=np.float64)


def max_chroma(lightness: ArrayLike, hue_deg: ArrayLike, iterations: int = 16) -> FloatArray:
    """Largest OKLCh chroma inside the sRGB gamut at each (lightness, hue), by bisection."""
    lightness = np.clip(np.asarray(lightness, dtype=np.float64), 0.0, 1.0)
    hue = np.broadcast_to(np.asarray(hue_deg, dtype=np.float64), lightness.shape)
    lo = np.zeros_like(lightness)
    hi = np.full_like(lightness, 0.4)
    for _ in range(iterations):
        mid = 0.5 * (lo + hi)
        rgb = linear_to_srgb(
            oklab_to_linear_srgb(oklch_to_oklab(np.stack([lightness, mid, hue], -1)))
        )
        inside = np.all((rgb >= -1e-9) & (rgb <= 1.0 + 1e-9), axis=-1)
        lo = np.where(inside, mid, lo)
        hi = np.where(inside, hi, mid)
    return lo


def soft_gamut_map(lab: ArrayLike, knee: float = 0.8) -> FloatArray:
    """Smoothly compress OKLab chroma into the sRGB gamut, preserving lightness and hue.

    Chroma below ``knee * C_max(L, h)`` is untouched; above it a tanh shoulder approaches the
    gamut boundary asymptotically. Unlike hard per-channel clipping this never shifts hue and
    keeps the colour map smooth, which matters once it is baked into a LUT.
    """
    if not 0.0 < knee < 1.0:
        raise ValueError("knee must be in (0, 1)")
    lch = oklab_to_oklch(lab)
    lightness = np.clip(lch[..., 0], 0.0, 1.0)
    c_max = max_chroma(lightness, lch[..., 2])
    start = knee * c_max
    span = np.maximum(c_max - start, 1e-9)
    c = lch[..., 1]
    compressed = start + span * np.tanh((c - start) / span)
    new_c = np.where(c > start, compressed, c)
    return oklch_to_oklab(np.stack([lightness, new_c, lch[..., 2]], axis=-1))


def to_hex(rgb: ArrayLike) -> list[str]:
    """Format sRGB colours in [0, 1] as ``#rrggbb`` strings."""
    arr = np.clip(np.asarray(rgb, dtype=np.float64).reshape(-1, 3), 0.0, 1.0)
    ints = np.rint(arr * 255.0).astype(int)
    return [f"#{r:02x}{g:02x}{b:02x}" for r, g, b in ints]
