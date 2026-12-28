"""Colour transfer by iterative sliced optimal transport in OKLab.

Implements the iterative distribution transfer (IDT) of Pitie, Kokaram & Dahyot: at each
iteration the source and reference colour clouds are projected onto a random orthonormal
basis, the three 1D marginals are matched exactly by quantile mapping (1D optimal
transport), and the source points move along those axes. The joint 3D distribution
converges to the reference in sliced Wasserstein distance.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from .color import oklab_to_srgb, skin_weight, soft_gamut_map, srgb_to_oklab

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class TransferConfig:
    """Options for :func:`transfer_colors`.

    Attributes:
        iterations: number of random rotations (sliced OT steps).
        relaxation: step size per iteration in (0, 1].
        luma_strength: fraction of the lightness displacement to keep.
        chroma_strength: fraction of the chroma (a, b) displacement to keep.
        protect_skin: in [0, 1]; how strongly skin-tone colours resist the transfer.
        skin_densify: extra skin-locus samples (fraction of the source count) added when
            protecting skin, so the fitted LUT is constrained across the whole skin locus.
        neutral_densify: extra gray-axis samples (fraction of the source count) so the whole
            neutral ramp is constrained, including levels the photos do not contain.
        anchor_tones: in [0, 1]; how strongly pure black and white keep their lightness, so
            a reference without deep shadows does not lift the blacks of every graded photo.
        seed: random seed for the rotations.
    """

    iterations: int = 24
    relaxation: float = 1.0
    luma_strength: float = 1.0
    chroma_strength: float = 1.0
    protect_skin: float = 0.0
    skin_densify: float = 0.15
    neutral_densify: float = 0.02
    anchor_tones: float = 1.0
    seed: int = 0

    def __post_init__(self) -> None:
        if self.iterations < 1:
            raise ValueError("iterations must be >= 1")
        if not 0.0 < self.relaxation <= 1.0:
            raise ValueError("relaxation must be in (0, 1]")
        if not 0.0 <= self.protect_skin <= 1.0:
            raise ValueError("protect_skin must be in [0, 1]")
        if not 0.0 <= self.anchor_tones <= 1.0:
            raise ValueError("anchor_tones must be in [0, 1]")
        if self.skin_densify < 0 or self.neutral_densify < 0:
            raise ValueError("densify fractions must be non-negative")
        if self.luma_strength < 0 or self.chroma_strength < 0:
            raise ValueError("strengths must be non-negative")


@dataclass(frozen=True)
class TransferResult:
    """Output of :func:`transfer_colors`."""

    source_lab: FloatArray
    transported_lab: FloatArray
    output_lab: FloatArray
    skin_weights: FloatArray
    swd_before: float
    swd_after: float

    @property
    def output_srgb(self) -> FloatArray:
        """Transferred colours as clipped sRGB."""
        return np.clip(oklab_to_srgb(soft_gamut_map(self.output_lab)), 0.0, 1.0)


def random_rotation(rng: np.random.Generator, dim: int = 3) -> FloatArray:
    """A uniformly random orthonormal matrix (QR of a Gaussian, sign-corrected)."""
    q, r = np.linalg.qr(rng.normal(size=(dim, dim)))
    return np.asarray(q * np.sign(np.diag(r)), dtype=np.float64)


def match_1d(values: FloatArray, target: FloatArray) -> FloatArray:
    """Exact 1D optimal transport by quantile matching; sizes may differ."""
    n = values.size
    order = np.argsort(values, kind="stable")
    ranks = np.empty(n, dtype=np.float64)
    ranks[order] = (np.arange(n) + 0.5) / n
    t_sorted = np.sort(target)
    t_q = (np.arange(t_sorted.size) + 0.5) / t_sorted.size
    return np.asarray(np.interp(ranks, t_q, t_sorted), dtype=np.float64)


def sliced_wasserstein(
    a: FloatArray, b: FloatArray, n_projections: int = 64, seed: int = 1234
) -> float:
    """Monte-Carlo sliced 2-Wasserstein distance between two point clouds."""
    rng = np.random.default_rng(seed)
    dirs = rng.normal(size=(n_projections, a.shape[1]))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    q = (np.arange(256) + 0.5) / 256
    pa = np.quantile(a @ dirs.T, q, axis=0)
    pb = np.quantile(b @ dirs.T, q, axis=0)
    return float(np.sqrt(np.mean((pa - pb) ** 2)))


def sliced_ot(
    source: FloatArray,
    target: FloatArray,
    iterations: int = 24,
    relaxation: float = 1.0,
    seed: int = 0,
) -> FloatArray:
    """Move ``source`` points (n, d) so their distribution matches ``target`` (m, d)."""
    if source.ndim != 2 or target.ndim != 2 or source.shape[1] != target.shape[1]:
        raise ValueError("source and target must be (n, d) and (m, d) arrays")
    rng = np.random.default_rng(seed)
    x = np.array(source, dtype=np.float64, copy=True)
    y = np.asarray(target, dtype=np.float64)
    for _ in range(iterations):
        rot = random_rotation(rng, x.shape[1])
        px = x @ rot
        py = y @ rot
        moved = np.empty_like(px)
        for j in range(px.shape[1]):
            moved[:, j] = match_1d(px[:, j], py[:, j])
        x += relaxation * (moved - px) @ rot.T
    return x


def sample_pixels(
    images: Sequence[NDArray[np.floating]], max_samples: int = 60_000, seed: int = 0
) -> FloatArray:
    """Pool pixels from several images with an equal budget per image (seeded)."""
    if not images:
        raise ValueError("at least one image is required")
    rng = np.random.default_rng(seed)
    per = max(1, max_samples // len(images))
    chunks = []
    for img in images:
        flat = np.asarray(img, dtype=np.float64).reshape(-1, 3)
        if flat.shape[0] > per:
            flat = flat[rng.choice(flat.shape[0], per, replace=False)]
        chunks.append(flat)
    return np.clip(np.concatenate(chunks, axis=0), 0.0, 1.0)


def skin_locus_samples(n: int, seed: int = 0) -> FloatArray:
    """Random sRGB colours covering the skin-tone locus (OKLCh), for densifying fits."""
    from .color import SKIN_HUE_DEG, oklch_to_oklab

    rng = np.random.default_rng(seed)
    lch = np.stack(
        [
            rng.uniform(0.25, 0.93, n),
            rng.uniform(0.02, 0.12, n),
            SKIN_HUE_DEG + rng.normal(0.0, 14.0, n),
        ],
        axis=-1,
    )
    rgb = oklab_to_srgb(oklch_to_oklab(lch))
    ok = np.all((rgb >= 0.0) & (rgb <= 1.0), axis=-1)
    return np.asarray(rgb[ok], dtype=np.float64)


def displacement_at(
    query_lab: FloatArray, source_lab: FloatArray, delta: FloatArray, k: int = 24
) -> FloatArray:
    """Estimate the transport displacement at new colours by inverse-distance kNN."""
    from scipy.spatial import cKDTree

    tree = cKDTree(source_lab)
    k = min(k, source_lab.shape[0])
    dist, idx = tree.query(query_lab, k=k)
    if k == 1:
        dist, idx = dist[:, None], idx[:, None]
    w = 1.0 / (dist + 1e-3)
    w /= w.sum(axis=1, keepdims=True)
    return np.asarray(np.einsum("nk,nkd->nd", w, delta[idx]), dtype=np.float64)


def tone_anchor_weight(lightness: FloatArray, anchor: float = 1.0) -> FloatArray:
    """Smooth weight that fades lightness displacement to zero at pure black and white."""
    lum = np.clip(lightness, 0.0, 1.0)
    lo = np.clip(lum / 0.25, 0.0, 1.0)
    hi = np.clip((1.0 - lum) / 0.08, 0.0, 1.0)
    g = (lo * lo * (3 - 2 * lo)) * (hi * hi * (3 - 2 * hi))
    return np.asarray(1.0 - anchor * (1.0 - g), dtype=np.float64)


def transfer_colors(
    source_rgb: FloatArray, reference_rgb: FloatArray, config: TransferConfig | None = None
) -> TransferResult:
    """Transfer the colour distribution of ``reference_rgb`` onto ``source_rgb``.

    Both inputs are (n, 3) / (m, 3) sRGB samples in [0, 1]. Returns per-sample OKLab
    colours before and after transport, with strength controls and skin protection applied
    to the displacement field (so the result is still a colour-to-colour function).
    """
    cfg = config or TransferConfig()
    src = srgb_to_oklab(np.asarray(source_rgb, dtype=np.float64).reshape(-1, 3))
    ref = srgb_to_oklab(np.asarray(reference_rgb, dtype=np.float64).reshape(-1, 3))
    moved = sliced_ot(src, ref, cfg.iterations, cfg.relaxation, cfg.seed)
    swd_before = sliced_wasserstein(src, ref)
    if cfg.neutral_densify > 0:
        # Pin the full gray axis (pure black to pure white): photos rarely contain every
        # level, and unconstrained ends would otherwise be extrapolated from midtones.
        k = max(64, int(cfg.neutral_densify * src.shape[0]))
        t = np.linspace(0.0, 1.0, k)
        ramp = srgb_to_oklab(np.stack([t, t, t], axis=-1))
        ramp_moved = ramp + displacement_at(ramp, src, moved - src)
        src = np.concatenate([src, ramp])
        moved = np.concatenate([moved, ramp_moved])
    if cfg.protect_skin > 0 and cfg.skin_densify > 0:
        # Densify the skin locus so the fitted lattice is pinned by protected targets there
        # instead of inheriting large displacements from neighbouring (unprotected) colours.
        extra = srgb_to_oklab(skin_locus_samples(int(cfg.skin_densify * src.shape[0]), cfg.seed))
        extra_moved = extra + displacement_at(extra, src, moved - src)
        src = np.concatenate([src, extra])
        moved = np.concatenate([moved, extra_moved])
    delta = moved - src
    delta[:, 0] *= cfg.luma_strength * tone_anchor_weight(src[:, 0], cfg.anchor_tones)
    delta[:, 1:] *= cfg.chroma_strength
    w = skin_weight(src)
    keep = 1.0 - cfg.protect_skin * w
    out = src + keep[:, None] * delta
    return TransferResult(
        source_lab=src,
        transported_lab=moved,
        output_lab=out,
        skin_weights=w,
        swd_before=swd_before,
        swd_after=sliced_wasserstein(out, ref),
    )
