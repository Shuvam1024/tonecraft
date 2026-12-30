"""A grade recipe: the photo-first pipeline that every command and the studio share.

A :class:`Recipe` chains, in a fixed order:

1. **auto** - auto calibration (white balance, exposure, roll-off, shadow lift, vibrance),
2. **local contrast** - the only spatial step (from the calibration),
3. **match** - a reference-photo colour match (sliced optimal transport, see
   :mod:`tonecraft.pipeline`),
4. **look** - a curated look, optionally blended with a second look,
5. **mix** - the selective OKLCh colour mixer.

Steps 1, 3, 4 and 5 are per-pixel colour functions, so :meth:`Recipe.to_lut` can bake the
whole colour pipeline into a ``.cube`` 3D LUT for other software (an optional pro export).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np
from numpy.typing import NDArray

from .calibrate import CalibrationParams, apply_color, apply_local_contrast
from .color import srgb_to_oklab
from .cube import Lut3D, apply, apply_image, blend, from_function
from .imageio import downscale
from .looks import look_lattice
from .mixer import Mix
from .pipeline import ExtractOptions, extract_lut

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class Recipe:
    auto: CalibrationParams | None = None
    match: Lut3D | None = None
    match_strength: float = 1.0
    look: str | None = None
    look_strength: float = 1.0
    blend_look: str | None = None
    blend_weight: float = 0.5
    mix: Mix = field(default_factory=Mix)

    def _look_lut(self) -> Lut3D | None:
        if not self.look:
            return None
        lut = look_lattice(self.look)
        if self.blend_look:
            lut = blend(lut, look_lattice(self.blend_look), self.blend_weight)
        return lut

    def color(self, rgb: NDArray[np.floating]) -> FloatArray:
        """The per-pixel colour part of the recipe on any ``(..., 3)`` array."""
        x = np.clip(np.asarray(rgb, dtype=np.float64), 0.0, 1.0)
        return self._after_auto(apply_color(x, self.auto) if self.auto else x)

    def _after_auto(self, x: FloatArray) -> FloatArray:
        shape = x.shape
        flat = x.reshape(-1, 3)
        if self.match is not None and self.match_strength:
            m = apply(self.match, flat)
            flat = np.clip(flat + self.match_strength * (m - flat), 0.0, 1.0)
        lut = self._look_lut()
        if lut is not None and self.look_strength:
            g = apply(lut, flat)
            flat = np.clip(flat + self.look_strength * (g - flat), 0.0, 1.0)
        if not self.mix.is_identity():
            flat = self.mix(flat)
        return flat.reshape(shape)

    def is_identity(self) -> bool:
        return (
            self.auto is None
            and (self.match is None or not self.match_strength)
            and (not self.look or not self.look_strength)
            and self.mix.is_identity()
        )

    def render(self, image: NDArray[np.floating], lattice_size: int = 33) -> FloatArray:
        """Grade a full photo (``(H, W, 3)``), including spatial local contrast.

        The per-pixel colour chain is baked into a ``lattice_size``^3 lattice once and
        applied with tetrahedral interpolation, so cost is independent of how many steps
        the recipe has (well under 1 dE00 from evaluating the chain on every pixel).
        """
        img = np.clip(np.asarray(image, dtype=np.float64), 0.0, 1.0)
        if self.is_identity():
            return img
        rest = self
        if self.auto is not None and self.auto.local_contrast:
            auto = self.auto
            pre = from_function(lambda x: apply_color(x, auto), size=lattice_size)
            img = apply_local_contrast(apply_image(pre, img), auto.local_contrast)
            rest = replace(self, auto=None)
            if rest.is_identity():
                return img
        return apply_image(from_function(rest.color, size=lattice_size), img)

    def to_lut(self, size: int = 33, title: str = "tonecraft grade") -> Lut3D:
        """Bake the colour pipeline (everything except local contrast) into a 3D LUT."""
        return from_function(self.color, size=size, title=title)

    def describe(self) -> list[str]:
        steps = []
        if self.auto:
            steps.append("auto calibration")
        if self.match is not None:
            steps.append(f"reference match x{self.match_strength:.2f}")
        if self.look:
            look = self.look + (
                f" + {self.blend_look} ({self.blend_weight:.0%})" if self.blend_look else ""
            )
            steps.append(f"look {look} x{self.look_strength:.2f}")
        if not self.mix.is_identity():
            steps.append("colour mix")
        return steps or ["no changes"]

    def to_dict(self) -> dict[str, Any]:
        return {
            "auto": self.auto.to_dict() if self.auto else None,
            "match": self.match is not None,
            "match_strength": self.match_strength,
            "look": self.look,
            "look_strength": self.look_strength,
            "blend_look": self.blend_look,
            "blend_weight": self.blend_weight,
            "mix": self.mix.to_dict(),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any], match: Lut3D | None = None) -> Recipe:
        auto = d.get("auto")
        return cls(
            auto=CalibrationParams.from_dict(auto) if isinstance(auto, dict) else None,
            match=match,
            match_strength=float(d.get("match_strength", 1.0)),
            look=d.get("look") or None,
            look_strength=float(d.get("look_strength", 1.0)),
            blend_look=d.get("blend_look") or None,
            blend_weight=float(d.get("blend_weight", 0.5)),
            mix=Mix.from_dict(d.get("mix")),
        )

    def with_(self, **kw: Any) -> Recipe:
        return replace(self, **kw)


def learn_match(
    photos: Sequence[NDArray[np.floating]],
    references: Sequence[NDArray[np.floating]],
    protect_skin: float = 0.7,
    smoothness: float = 0.15,
    size: int = 33,
    fast: bool = False,
) -> Lut3D:
    """Learn the colour transform that makes ``photos`` look like ``references``."""
    src = [downscale(p, 480) for p in photos]
    ref = [downscale(r, 480) for r in references]
    opts = ExtractOptions(
        size=size,
        protect_skin=protect_skin,
        smoothness=smoothness,
        title="reference match",
        max_samples=20_000 if fast else 60_000,
        iterations=14 if fast else 24,
    )
    return extract_lut(src, ref, opts).lut


#: Largest mean OKLab colour change (a and b only) a reference match makes before it is
#: eased. Matches to a similar reference stay below this; matches to a very different
#: reference shift colour far more and can wash out or recolour the photo.
MATCH_COLOUR_LIMIT = 0.032


def guarded_match_strength(image: NDArray[np.floating], lut: Lut3D, strength: float) -> float:
    """Ease a reference match that would change the photo too much.

    The match is measured on a small copy at the requested strength. If the mean OKLab
    colour change is above ``MATCH_COLOUR_LIMIT``, the strength is scaled down so the change
    lands near that limit. The requested strength is never increased.
    """
    if strength <= 0.0:
        return strength
    base = np.clip(downscale(image, 480), 0.0, 1.0)
    out = Recipe(match=lut, match_strength=strength).render(base)
    before = srgb_to_oklab(base)
    after = srgb_to_oklab(out)
    change = float(np.linalg.norm(after[..., 1:] - before[..., 1:], axis=2).mean())
    if change <= MATCH_COLOUR_LIMIT:
        return strength
    return float(strength * MATCH_COLOUR_LIMIT / change)
