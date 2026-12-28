"""The curated look library: what each look does and which scenes it suits.

Looks are pure colour functions (see :mod:`tonecraft.presets`). For speed, a look is applied
to photos through a cached internal 33^3 lattice with tetrahedral interpolation, which
reproduces the analytic function to well under 1 dE00 at a fraction of the cost.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np
from numpy.typing import NDArray

from .cube import Lut3D, apply_image, blend, from_function
from .presets import PRESET_DESCRIPTIONS, PRESETS

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class Look:
    name: str
    description: str
    fn: Callable[[FloatArray], FloatArray]
    #: Affinity (-1..1) for each scene feature of :meth:`SceneAnalysis.features`.
    affinity: dict[str, float] = field(default_factory=dict)


_AFFINITY: dict[str, dict[str, float]] = {
    "warm-portra": {"portrait": 0.9, "warm": 0.5, "contrasty": 0.3, "night": -0.6, "cool": -0.3},
    "clean-editorial": {"portrait": 0.6, "bright": 0.6, "flat": 0.4, "dark": -0.6, "night": -0.6},
    "moody-cinema": {"dark": 0.6, "cool": 0.5, "landscape": 0.3, "bright": -0.5, "colorful": -0.3},
    "crisp-velvia": {"landscape": 0.9, "muted": 0.4, "flat": 0.4, "portrait": -0.7, "night": -0.4},
    "night-halation": {
        "night": 1.0,
        "dark": 0.5,
        "colorful": 0.3,
        "bright": -0.6,
        "portrait": -0.2,
    },
    "silver-mono": {"contrasty": 0.6, "muted": 0.6, "colorful": -0.6, "portrait": 0.1},
}

LOOKS: dict[str, Look] = {
    name: Look(name, PRESET_DESCRIPTIONS[name], fn, _AFFINITY.get(name, {}))
    for name, fn in PRESETS.items()
}


def look_function(name: str) -> Callable[[FloatArray], FloatArray]:
    """The analytic colour function of a named look."""
    try:
        return LOOKS[name].fn
    except KeyError as exc:
        raise ValueError(f"unknown look {name!r}; choose from {', '.join(LOOKS)}") from exc


@lru_cache(maxsize=32)
def look_lattice(name: str, size: int = 33) -> Lut3D:
    """Cached internal lattice of a look (also what ``export-lut`` writes)."""
    return from_function(look_function(name), size=size, title=name)


def render_look(
    image: NDArray[np.floating],
    name: str,
    strength: float = 1.0,
    blend_with: str | None = None,
    blend_weight: float = 0.5,
) -> FloatArray:
    """Grade a photo with a look, optionally blended with a second look."""
    lut = look_lattice(name)
    if blend_with:
        lut = blend(lut, look_lattice(blend_with), blend_weight)
    return apply_image(lut, image, strength=strength)
