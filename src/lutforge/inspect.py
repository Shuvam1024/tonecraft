"""LUT quality inspector: smoothness, banding risk, tone, clipping and colour fidelity."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray

from .color import (
    COLORCHECKER_NAMES,
    COLORCHECKER_SRGB,
    SKIN_NAMES,
    SKIN_TONES_SRGB,
    delta_e_2000_srgb,
    oklab_to_oklch,
    srgb_to_oklab,
)
from .cube import Lut3D, apply_tetrahedral, lattice_coords, normalize_domain

FloatArray = NDArray[np.float64]

#: Curvature RMS (continuous units) that smooth creative looks stay under.
CURVATURE_BASELINE = 4.0
#: Scale of the exponential banding-risk mapping.
CURVATURE_SCALE = 40.0
#: Input OKLab lightness band edges for split-toning analysis.
TONE_BANDS: dict[str, tuple[float, float]] = {
    "shadows": (0.0, 0.35),
    "midtones": (0.35, 0.7),
    "highlights": (0.7, 1.01),
}


@dataclass
class ToneTint:
    """Average tint of a tonal band (OKLab a/b, hue in degrees, chroma)."""

    a: float
    b: float
    hue_deg: float
    chroma: float


@dataclass
class LutReport:
    """Structured health report for a 3D LUT."""

    title: str
    size: int
    gradient_energy: float
    curvature_rms: float
    max_slope: float
    banding_risk: float
    gray_reversals: int
    min_gray_slope: float
    lightness_reversal_fraction: float
    clipped_fraction: float
    gray_tint: float
    colorchecker_de_mean: float
    colorchecker_de_max: float
    skin_de_mean: float
    skin_de_max: float
    split_toning: dict[str, ToneTint]
    tone_curve: list[tuple[float, float]]
    colorchecker_de: dict[str, float] = field(default_factory=dict)
    skin_de: dict[str, float] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

    @property
    def verdict(self) -> str:
        if self.banding_risk >= 60 or self.gray_reversals > 0:
            return "risky"
        if self.banding_risk >= 25 or self.clipped_fraction > 0.05 or self.skin_de_max > 15:
            return "caution"
        return "healthy"

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["verdict"] = self.verdict
        return d

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)

    def format_text(self) -> str:
        lines = [
            f"LUT: {self.title or '(untitled)'}  [{self.size}^3]  verdict: {self.verdict.upper()}",
            "",
            "Smoothness",
            f"  banding risk            {self.banding_risk:6.1f} / 100",
            f"  curvature RMS           {self.curvature_rms:8.3f}",
            f"  gradient energy         {self.gradient_energy:8.3f}",
            f"  max local slope         {self.max_slope:8.3f}",
            "Tone",
            f"  gray-ramp reversals     {self.gray_reversals:6d}",
            f"  min gray slope          {self.min_gray_slope:8.3f}",
            f"  lightness reversals     {100 * self.lightness_reversal_fraction:7.2f} % of edges",
            f"  gray tint (OKLab C)     {self.gray_tint:8.4f}",
            "Gamut",
            f"  clipped nodes           {100 * self.clipped_fraction:7.2f} %",
            "Colour fidelity (CIEDE2000)",
            f"  ColorChecker mean / max {self.colorchecker_de_mean:6.2f}"
            f" / {self.colorchecker_de_max:.2f}",
            f"  skin I-VI   mean / max  {self.skin_de_mean:6.2f} / {self.skin_de_max:.2f}",
            "Split toning (hue deg, chroma)",
        ]
        for band, t in self.split_toning.items():
            lines.append(f"  {band:<11} {t.hue_deg:6.1f} deg  C={t.chroma:.4f}")
        if self.warnings:
            lines.append("Warnings")
            lines.extend(f"  - {w}" for w in self.warnings)
        return "\n".join(lines)


def _diffs(offset: FloatArray, order: int) -> list[FloatArray]:
    return [np.diff(offset, n=order, axis=ax) for ax in range(3)]


def gray_ramp(n: int = 1024) -> FloatArray:
    t = np.linspace(0.0, 1.0, n)
    return np.stack([t, t, t], axis=-1)


def inspect_lut(lut: Lut3D) -> LutReport:
    """Audit a LUT and return a :class:`LutReport`."""
    lut = normalize_domain(lut)
    n = lut.size
    table = lut.table
    ident = lattice_coords(n)
    offset = table - ident

    d1 = _diffs(offset, 1)
    d2 = _diffs(offset, 2) if n >= 3 else [np.zeros(1)]
    gradient_energy = float(np.mean([np.mean(d**2) for d in d1]) * (n - 1) ** 2)
    curvature_rms = float(np.sqrt(np.mean([np.mean(d**2) for d in d2])) * (n - 1) ** 2)
    out_d1 = [np.diff(table, axis=ax) for ax in range(3)]
    max_slope = float(max(np.max(np.abs(d)) for d in out_d1) * (n - 1))

    ramp = gray_ramp()
    ramp_out = np.clip(apply_tetrahedral(lut, ramp), 0.0, 1.0)
    ramp_lab = srgb_to_oklab(ramp_out)
    dl = np.diff(ramp_lab[:, 0])
    gray_reversals = int(np.sum(dl < -1e-6))
    slope = dl * (ramp.shape[0] - 1)
    min_gray_slope = float(np.min(slope))
    gray_tint = float(np.mean(np.hypot(ramp_lab[:, 1], ramp_lab[:, 2])))

    lab_nodes = srgb_to_oklab(np.clip(table, 0.0, 1.0))[..., 0]
    edges = [np.diff(lab_nodes, axis=ax) for ax in range(3)]
    lightness_reversal_fraction = float(
        sum(np.sum(e < -1e-4) for e in edges) / sum(e.size for e in edges)
    )

    eps = 1e-4
    interior = (ident > 0.5 / (n - 1)) & (ident < 1.0 - 0.5 / (n - 1))
    at_edge = (table <= eps) | (table >= 1.0 - eps)
    clipped_fraction = float(np.mean(np.any(at_edge & interior, axis=-1)))

    cc_out = np.clip(apply_tetrahedral(lut, COLORCHECKER_SRGB), 0.0, 1.0)
    cc_de = delta_e_2000_srgb(COLORCHECKER_SRGB, cc_out)
    skin_out = np.clip(apply_tetrahedral(lut, SKIN_TONES_SRGB), 0.0, 1.0)
    skin_de = delta_e_2000_srgb(SKIN_TONES_SRGB, skin_out)

    in_ramp_l = srgb_to_oklab(ramp)[:, 0]
    split: dict[str, ToneTint] = {}
    for band, (lo, hi) in TONE_BANDS.items():
        sel = (in_ramp_l >= lo) & (in_ramp_l < hi)
        if not np.any(sel):
            split[band] = ToneTint(0.0, 0.0, 0.0, 0.0)
            continue
        a = float(ramp_lab[sel, 1].mean())
        b = float(ramp_lab[sel, 2].mean())
        lch = oklab_to_oklch(np.array([0.5, a, b]))
        hue = float(lch[2]) if lch[1] > 1e-4 else 0.0
        split[band] = ToneTint(a, b, hue, float(lch[1]))

    idx = np.linspace(0, ramp.shape[0] - 1, 33).astype(int)
    in_l = srgb_to_oklab(ramp[idx])[:, 0]
    tone = [(float(i), float(o)) for i, o in zip(in_l, ramp_lab[idx, 0], strict=True)]

    risk = 100.0 * (1.0 - np.exp(-max(0.0, curvature_rms - CURVATURE_BASELINE) / CURVATURE_SCALE))
    risk += 15.0 * min(gray_reversals, 4)
    if min_gray_slope < 0.05:
        risk += 10.0
    banding_risk = float(min(100.0, risk))

    warnings = []
    if gray_reversals:
        warnings.append(f"{gray_reversals} tone reversals on the gray ramp (solarization)")
    if min_gray_slope < 0.05:
        warnings.append("flat gray-ramp segment: shadows or highlights may posterize")
    if banding_risk >= 25:
        warnings.append("high lattice curvature: may band on smooth skies and skin gradients")
    if clipped_fraction > 0.05:
        warnings.append(f"{100 * clipped_fraction:.1f}% of interior nodes clip to 0 or 1")
    if float(np.max(skin_de)) > 15:
        warnings.append("large skin-tone shift: check portraits")

    return LutReport(
        title=lut.title,
        size=n,
        gradient_energy=gradient_energy,
        curvature_rms=curvature_rms,
        max_slope=max_slope,
        banding_risk=banding_risk,
        gray_reversals=gray_reversals,
        min_gray_slope=min_gray_slope,
        lightness_reversal_fraction=lightness_reversal_fraction,
        clipped_fraction=clipped_fraction,
        gray_tint=gray_tint,
        colorchecker_de_mean=float(np.mean(cc_de)),
        colorchecker_de_max=float(np.max(cc_de)),
        skin_de_mean=float(np.mean(skin_de)),
        skin_de_max=float(np.max(skin_de)),
        split_toning=split,
        tone_curve=tone,
        colorchecker_de={k: float(v) for k, v in zip(COLORCHECKER_NAMES, cc_de, strict=True)},
        skin_de={k: float(v) for k, v in zip(SKIN_NAMES, skin_de, strict=True)},
        warnings=warnings,
    )
