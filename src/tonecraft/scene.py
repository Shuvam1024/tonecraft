"""Scene analysis and the look recommender.

:func:`analyze_scene` measures what matters for colour decisions: skin presence, lighting
mood (key, contrast, warmth, low-key night light), colourfulness, sky / foliage coverage,
residual colour cast and the dominant OKLab palette and harmony.

:func:`recommend_looks` ranks every curated look for a photo. Each look declares an affinity
profile over interpretable scene features; the score is the affinity-weighted feature
match plus a measured skin-safety term (CIEDE2000 drift the look would cause on the photo's
own skin pixels). Every recommendation comes with the reasons that produced it.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray

from .calibrate import _sample, estimate_illuminant, skin_regions
from .color import delta_e_2000, skin_weight, srgb_to_lab, srgb_to_oklab
from .looks import LOOKS, look_function
from .palette import extract_palette

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class SceneAnalysis:
    """Interpretable scene features, all in [0, 1] unless noted."""

    skin: float
    portrait: float
    key: float
    contrast: float
    colorfulness: float
    warmth: float
    coolness: float
    night: float
    sky: float
    foliage: float
    cast_k: float  # estimated illuminant CCT (K)
    harmony: str
    palette: list[str] = field(default_factory=list)
    mood: str = "neutral"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def features(self) -> dict[str, float]:
        """The numeric features the recommender scores against."""
        return {
            "portrait": self.portrait,
            "bright": float(np.clip((self.key - 0.45) / 0.25, 0.0, 1.0)),
            "dark": float(np.clip((0.45 - self.key) / 0.2, 0.0, 1.0)),
            "flat": float(np.clip((0.6 - self.contrast) / 0.3, 0.0, 1.0)),
            "contrasty": float(np.clip((self.contrast - 0.6) / 0.25, 0.0, 1.0)),
            "colorful": self.colorfulness,
            "muted": 1.0 - self.colorfulness,
            "warm": self.warmth,
            "cool": self.coolness,
            "night": self.night,
            "landscape": float(np.clip(1.6 * (self.sky + self.foliage), 0.0, 1.0)),
        }


def _smooth(x: float, lo: float, hi: float) -> float:
    return float(np.clip((x - lo) / (hi - lo), 0.0, 1.0))


def analyze_scene(image: NDArray[np.floating], seed: int = 0) -> SceneAnalysis:
    """Measure the scene features used by the recommender and the studio."""
    px = _sample(image, 60_000, seed)
    lab = srgb_to_oklab(px)
    lum = lab[:, 0]
    chroma = np.hypot(lab[:, 1], lab[:, 2])
    hue = np.degrees(np.arctan2(lab[:, 2], lab[:, 1])) % 360.0
    sk, blob = skin_regions(image)
    key = float(np.median(lum))
    contrast = float(np.quantile(lum, 0.95) - np.quantile(lum, 0.05))
    colorful = _smooth(float(np.quantile(chroma, 0.9)), 0.05, 0.2)
    sat = chroma > 0.04
    warm = float(np.mean(sat & (hue > 30) & (hue < 110)))
    cool = float(np.mean(sat & (hue > 180) & (hue < 290)))
    bright_sat = float(np.mean((lum > 0.7) & (chroma > 0.1)))
    night = _smooth(float(np.mean(lum < 0.3)), 0.45, 0.8) * _smooth(
        bright_sat + float(np.mean(lum > 0.85)), 0.005, 0.04
    )
    sky = float(np.mean((hue > 200) & (hue < 285) & (chroma > 0.03) & (lum > 0.45)))
    foliage = float(np.mean((hue > 110) & (hue < 170) & (chroma > 0.04)))
    _, info = estimate_illuminant(image, seed=seed)
    pal = extract_palette(px, n_colors=5, seed=seed)
    warmth = _smooth(warm, 0.05, 0.4)
    coolness = _smooth(cool, 0.05, 0.4)
    if night > 0.5:
        mood = "low-key night light"
    elif warmth > 0.5 and warmth > coolness:
        mood = "warm / golden light"
    elif coolness > 0.5:
        mood = "cool / blue light"
    elif key > 0.65:
        mood = "bright / high-key"
    elif key < 0.35:
        mood = "dark / low-key"
    else:
        mood = "neutral daylight"
    return SceneAnalysis(
        skin=sk,
        portrait=_smooth(sk, 0.025, 0.06) * _smooth(blob, 0.03, 0.06),
        key=key,
        contrast=contrast,
        colorfulness=colorful,
        warmth=warmth,
        coolness=coolness,
        night=night,
        sky=sky,
        foliage=foliage,
        cast_k=float(info["cct"]),
        harmony=pal.harmony,
        palette=[c.hex for c in pal.colors],
        mood=mood,
    )


@dataclass(frozen=True)
class Recommendation:
    look: str
    score: float  # 0..100
    reasons: list[str]
    skin_de: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


_REASON_TEXT = {
    "portrait": "people / skin in frame",
    "bright": "bright, high-key exposure",
    "dark": "dark, low-key exposure",
    "flat": "flat light that benefits from contrast",
    "contrasty": "strong contrast",
    "colorful": "rich colour",
    "muted": "muted colour",
    "warm": "warm light",
    "cool": "cool light",
    "night": "night / artificial light",
    "landscape": "landscape colour",
}


def _sky_and_foliage_reason(image: NDArray[np.floating], analysis: SceneAnalysis) -> str | None:
    """Name sky or foliage only when the pixels support that claim.

    Blue pixels are counted as sky only when they sit mostly in the top third and the
    frame is not a deep blue underwater scene. Green pixels are counted as foliage.
    If neither is supported, the reason is left out.
    """
    small = np.clip(np.asarray(image, dtype=np.float32), 0.0, 1.0)
    lab = srgb_to_oklab(small)
    lum = lab[..., 0]
    chroma = np.hypot(lab[..., 1], lab[..., 2])
    hue = np.degrees(np.arctan2(lab[..., 2], lab[..., 1])) % 360.0
    sky = (hue > 200) & (hue < 285) & (chroma > 0.03) & (lum > 0.45)
    h = sky.shape[0]
    top = float(sky[: max(h // 3, 1)].mean())
    bot = float(sky[2 * h // 3 :].mean())
    median_b = float(np.median(lab[..., 2]))
    sky_ok = analysis.sky >= 0.08 and top >= 0.30 and top >= 2.0 * bot and median_b >= -0.08
    foliage_ok = analysis.foliage >= 0.10
    if sky_ok and foliage_ok:
        return "sky and foliage"
    if sky_ok:
        return "sky"
    if foliage_ok:
        return "foliage"
    return None


def skin_drift(image: NDArray[np.floating], look: str, seed: int = 0) -> float | None:
    """Mean CIEDE2000 shift the look causes on the photo's own skin pixels (None if no skin)."""
    px = _sample(image, 40_000, seed)
    lab = srgb_to_oklab(px)
    skin = px[skin_weight(lab) > 0.5]
    if skin.shape[0] < 30:
        return None
    out = look_function(look)(skin)
    return float(delta_e_2000(srgb_to_lab(skin), srgb_to_lab(out)).mean())


def recommend_looks(
    image: NDArray[np.floating],
    top: int | None = None,
    analysis: SceneAnalysis | None = None,
    seed: int = 0,
) -> list[Recommendation]:
    """Rank every curated look for this photo, best first, with reasons."""
    a = analysis or analyze_scene(image, seed)
    feats = a.features()
    recs: list[Recommendation] = []
    for name, look in LOOKS.items():
        contributions = {k: w * feats.get(k, 0.0) for k, w in look.affinity.items()}
        raw = sum(contributions.values())
        norm = sum(abs(w) for w in look.affinity.values()) or 1.0
        score = 50.0 + 50.0 * raw / norm
        landscape_reason = _sky_and_foliage_reason(image, a)
        reasons = []
        for k, v in sorted(contributions.items(), key=lambda kv: -abs(kv[1])):
            if abs(v) < 0.15:
                continue
            # Skin-coloured pixels are not reliable evidence of people: food, wood,
            # walls and sunset light match the same range. Do not claim people or skin.
            if k == "portrait":
                continue
            if k == "landscape":
                if landscape_reason is None:
                    continue
                label = landscape_reason
            else:
                label = _REASON_TEXT.get(k, k)
            reasons.append(f"{'+' if v > 0 else '-'} {label}")
            if len(reasons) == 3:
                break
        de = skin_drift(image, name, seed) if a.portrait > 0.2 else None
        if de is not None:
            penalty = float(np.clip((de - 4.0) * 2.0, 0.0, 25.0)) * a.portrait
            score -= penalty
        recs.append(Recommendation(name, float(np.clip(score, 0.0, 100.0)), reasons, de))
    recs.sort(key=lambda r: -r.score)
    return recs[:top] if top else recs


def palette_swatch(hexes: list[str]) -> FloatArray:
    """(1, n, 3) sRGB array of palette colours (for figures)."""
    rgb = [[int(h[i : i + 2], 16) / 255.0 for i in (1, 3, 5)] for h in hexes]
    return np.asarray([rgb], dtype=np.float64)


__all__ = [
    "Recommendation",
    "SceneAnalysis",
    "analyze_scene",
    "palette_swatch",
    "recommend_looks",
    "skin_drift",
]
