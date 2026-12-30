from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from tonecraft.color import srgb_to_oklab
from tonecraft.harmonize import harmonize_shoot
from tonecraft.imageio import downscale, load_image

SHOOT = Path("/workspace/real-photo-tests/media-tools/tonecraft/shoots/halfdome")


def _shoot() -> tuple[list[str], list[np.ndarray]]:
    if not SHOOT.exists():
        pytest.skip("real-photo shoot not present")
    files = sorted(SHOOT.glob("*.jpg"))
    return [f.name for f in files], [downscale(load_image(f), 700) for f in files]


def _rock_warmth(img: np.ndarray) -> float:
    """Median OKLab b of the sunlit rock face (left-centre of halfdome-19)."""
    lab = srgb_to_oklab(img)
    h, w = lab.shape[:2]
    rock = lab[int(h * 0.25) : int(h * 0.70), int(w * 0.40) : int(w * 0.62)]
    return float(np.median(rock[..., 2]))


def test_match_shoot_keeps_golden_light_on_halfdome_19() -> None:
    names, imgs = _shoot()
    i = names.index("halfdome-19.jpg")
    res = harmonize_shoot(imgs, names=names)
    before = _rock_warmth(imgs[i])
    after = _rock_warmth(res.images[i])
    assert before > 0.04
    # the golden face must not be cooled toward the rest of the shoot
    assert after > before - 0.012
    g = res.corrections[i].wb_gains
    assert g[2] <= g[0] + 0.02
    assert res.corrections[i].chroma_scale >= 0.99


def test_match_shoot_still_harmonizes_the_other_halfdome_frames() -> None:
    names, imgs = _shoot()
    res = harmonize_shoot(imgs, names=names)
    i = names.index("halfdome-13.jpg")
    # halfdome-13 is cooler than the set and should still be warmed
    assert res.corrections[i].wb_gains[0] > res.corrections[i].wb_gains[2]
