"""Perceptual palette extraction (k-means in OKLab) and colour-harmony classification."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from .color import oklab_to_oklch, oklab_to_srgb, srgb_to_oklab, to_hex

FloatArray = NDArray[np.float64]

#: Minimum OKLab chroma for a cluster to count as chromatic in harmony analysis.
CHROMATIC_MIN = 0.04


@dataclass(frozen=True)
class PaletteColor:
    hex: str
    rgb: tuple[float, float, float]
    oklch: tuple[float, float, float]
    weight: float


@dataclass(frozen=True)
class Palette:
    colors: list[PaletteColor]
    harmony: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "harmony": self.harmony,
            "colors": [
                {"hex": c.hex, "rgb": c.rgb, "oklch": c.oklch, "weight": c.weight}
                for c in self.colors
            ],
        }


def kmeans(
    x: FloatArray, k: int, seed: int = 0, iterations: int = 30
) -> tuple[FloatArray, NDArray[np.int64]]:
    """Seeded k-means++ / Lloyd clustering. Returns (centres (k, d), labels (n,))."""
    if k < 1:
        raise ValueError("k must be >= 1")
    n = x.shape[0]
    if n == 0:
        raise ValueError("cannot cluster an empty array")
    k = min(k, n)
    rng = np.random.default_rng(seed)
    centres = [x[rng.integers(n)]]
    d2 = np.sum((x - centres[0]) ** 2, axis=1)
    for _ in range(1, k):
        total = d2.sum()
        idx = rng.integers(n) if total <= 0 else rng.choice(n, p=d2 / total)
        centres.append(x[idx])
        d2 = np.minimum(d2, np.sum((x - x[idx]) ** 2, axis=1))
    c = np.array(centres)
    labels = np.zeros(n, dtype=np.int64)
    for _ in range(iterations):
        dist = np.sum((x[:, None, :] - c[None, :, :]) ** 2, axis=2)
        new_labels = np.argmin(dist, axis=1).astype(np.int64)
        for j in range(k):
            members = x[new_labels == j]
            if members.size:
                c[j] = members.mean(axis=0)
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
    return c, labels


def _circ_diff(a: float, b: float) -> float:
    d = abs(a - b) % 360.0
    return min(d, 360.0 - d)


def classify_harmony(hues: Sequence[float], tolerance: float = 30.0) -> str:
    """Classify a set of hue angles (degrees) into a classic colour-harmony scheme."""
    hs = [float(h) % 360.0 for h in hues]
    if not hs:
        return "neutral"
    spread = max((_circ_diff(a, b) for a in hs for b in hs), default=0.0)
    if spread <= 30.0:
        return "monochromatic"
    if spread <= 75.0:
        return "analogous"
    templates = {
        "complementary": (0.0, 180.0),
        "split-complementary": (0.0, 150.0, 210.0),
        "triadic": (0.0, 120.0, 240.0),
    }
    best_name, best_err = "diverse", tolerance
    for name, offsets in templates.items():
        for anchor in hs:
            points = [(anchor + o) % 360.0 for o in offsets]
            nearest = [min(range(len(points)), key=lambda i: _circ_diff(h, points[i])) for h in hs]
            if len(set(nearest)) != len(points):
                continue  # every template point must be represented
            err = max(_circ_diff(h, points[j]) for h, j in zip(hs, nearest, strict=True))
            if err < best_err - 1e-9:
                best_name, best_err = name, err
    return best_name


def extract_palette(
    images: Sequence[NDArray[np.floating]] | NDArray[np.floating],
    n_colors: int = 6,
    seed: int = 0,
    max_samples: int = 50_000,
) -> Palette:
    """Dominant perceptual palette of one image, several images or an (n, 3) pixel array."""
    if isinstance(images, np.ndarray):
        pix = images.reshape(-1, 3).astype(np.float64)
    else:
        if not images:
            raise ValueError("at least one image is required")
        pix = np.concatenate([np.asarray(im, dtype=np.float64).reshape(-1, 3) for im in images])
    rng = np.random.default_rng(seed)
    if pix.shape[0] > max_samples:
        pix = pix[rng.choice(pix.shape[0], max_samples, replace=False)]
    lab = srgb_to_oklab(np.clip(pix, 0.0, 1.0))
    centres, labels = kmeans(lab, n_colors, seed=seed)
    weights = np.bincount(labels, minlength=centres.shape[0]) / labels.size
    order = np.argsort(-weights)
    rgb = np.clip(oklab_to_srgb(centres), 0.0, 1.0)
    lch = oklab_to_oklch(centres)
    hexes = to_hex(rgb)
    colors = [
        PaletteColor(
            hex=hexes[i],
            rgb=(float(rgb[i, 0]), float(rgb[i, 1]), float(rgb[i, 2])),
            oklch=(float(lch[i, 0]), float(lch[i, 1]), float(lch[i, 2])),
            weight=float(weights[i]),
        )
        for i in order
        if weights[i] > 0
    ]
    hues = [c.oklch[2] for c in colors if c.oklch[1] >= CHROMATIC_MIN and c.weight >= 0.03]
    return Palette(colors=colors, harmony=classify_harmony(hues))
