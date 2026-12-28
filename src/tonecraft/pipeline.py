"""End-to-end look extraction: images in, smooth skin-safe ``Lut3D`` out."""

from __future__ import annotations

import os
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from .color import oklab_to_srgb
from .cube import Lut3D
from .fitter import FitResult, Method, fit_lut
from .imageio import downscale, list_images, load_image
from .samples import calibration_set
from .transfer import TransferConfig, TransferResult, sample_pixels, transfer_colors

ImageArray = NDArray[Any]

#: Images are downscaled to this longest side before sampling (speed, no quality loss
#: for colour statistics).
ANALYSIS_SIDE = 768
#: Extra data-term weight for protected skin samples (scaled by protect_skin * skin weight).
SKIN_FIDELITY = 8.0


@dataclass(frozen=True)
class ExtractOptions:
    """User-facing options of :func:`extract_lut` (mirrors the CLI flags)."""

    size: int = 33
    smoothness: float = 0.15
    protect_skin: float = 0.7
    luma_strength: float = 1.0
    chroma_strength: float = 1.0
    iterations: int = 24
    anchor_tones: float = 1.0
    method: Method = "lattice"
    max_samples: int = 60_000
    seed: int = 0
    title: str = "tonecraft look"


@dataclass(frozen=True)
class ExtractionResult:
    """The baked LUT plus everything needed to explain how it was made."""

    lut: Lut3D
    transfer: TransferResult
    fit: FitResult
    options: ExtractOptions
    n_source_images: int
    n_reference_images: int
    notes: list[str] = field(default_factory=list)

    def summary(self) -> dict[str, float | int | str]:
        return {
            "title": self.lut.title,
            "size": self.lut.size,
            "method": self.fit.method,
            "source_images": self.n_source_images,
            "reference_images": self.n_reference_images,
            "samples": int(self.transfer.source_lab.shape[0]),
            "swd_before": round(self.transfer.swd_before, 5),
            "swd_after": round(self.transfer.swd_after, 5),
            "fit_rmse": round(self.fit.rmse, 5),
            "fit_seconds": round(self.fit.seconds, 3),
            "gray_axis_corrections": self.fit.gray_corrections,
        }


def load_images(path: str | os.PathLike[str], max_side: int = ANALYSIS_SIDE) -> list[ImageArray]:
    """Load one image or every image in a folder, downscaled for analysis."""
    return [downscale(load_image(p), max_side) for p in list_images(path)]


def resolve_source(source: str | os.PathLike[str] | None) -> list[ImageArray]:
    """``None`` or ``"neutral"`` gives the built-in calibration set; otherwise load images."""
    if source is None or (isinstance(source, str) and source.lower() == "neutral"):
        return calibration_set()
    return load_images(Path(source))


def extract_lut(
    sources: Sequence[ImageArray] | None,
    references: Sequence[ImageArray],
    options: ExtractOptions | None = None,
) -> ExtractionResult:
    """Learn a look from reference image(s) and bake it into a smooth 3D LUT.

    Args:
        sources: images whose colours define the domain of the mapping, or ``None`` for the
            built-in neutral calibration set (a general-purpose look).
        references: one reference photo or several (a moodboard).
        options: extraction options.
    """
    opts = options or ExtractOptions()
    if not references:
        raise ValueError("at least one reference image is required")
    src_imgs = list(sources) if sources else calibration_set()
    src = sample_pixels(src_imgs, opts.max_samples, seed=opts.seed)
    ref = sample_pixels(list(references), opts.max_samples, seed=opts.seed + 1)
    cfg = TransferConfig(
        iterations=opts.iterations,
        luma_strength=opts.luma_strength,
        chroma_strength=opts.chroma_strength,
        protect_skin=opts.protect_skin,
        anchor_tones=opts.anchor_tones,
        seed=opts.seed,
    )
    tr = transfer_colors(src, ref, cfg)
    fit_inputs = np.clip(oklab_to_srgb(tr.source_lab), 0.0, 1.0)
    # Protected skin colours get a heavier data term so smoothing cannot drag them along
    # with their (strongly graded) neighbours.
    weights = 1.0 + SKIN_FIDELITY * opts.protect_skin * tr.skin_weights
    fit = fit_lut(
        fit_inputs,
        tr.output_srgb,
        size=opts.size,
        smoothness=opts.smoothness,
        method=opts.method,
        title=opts.title,
        seed=opts.seed,
        sample_weight=weights,
    )
    notes = []
    if fit.gray_corrections:
        notes.append(f"neutral axis: corrected {fit.gray_corrections} non-monotonic gray nodes")
    return ExtractionResult(
        lut=fit.lut,
        transfer=tr,
        fit=fit,
        options=opts,
        n_source_images=len(src_imgs),
        n_reference_images=len(references),
        notes=notes,
    )
