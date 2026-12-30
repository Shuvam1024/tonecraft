from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from tonecraft.calibrate import auto_calibrate
from tonecraft.color import srgb_to_oklab
from tonecraft.imageio import downscale, load_image

REAL = Path("/workspace/real-photo-tests/media-tools/tonecraft/in")
BACKLIT = REAL / "22_backlit_portrait_ray_of_light_nikon_d90.jpg"
FLASH = REAL / "14_birthday_party_flash_kids_samsung_j2.jpg"


def _load(path: Path) -> np.ndarray:
    if not path.exists():
        pytest.skip("real-photo corpus not present")
    return downscale(load_image(path), 800)


def _background(img: np.ndarray) -> np.ndarray:
    lab = srgb_to_oklab(img)
    w = lab.shape[1]
    return lab[:, int(w * 0.55) :].reshape(-1, 3).mean(axis=0)


def test_backlit_low_key_portrait_is_not_over_lifted() -> None:
    img = _load(BACKLIT)
    res = auto_calibrate(img)
    assert 0.0 < res.params.exposure_ev <= 0.6
    before = float(srgb_to_oklab(img)[..., 0].mean())
    after = float(srgb_to_oklab(res.image)[..., 0].mean())
    assert after - before < 0.07


def test_backlit_low_key_portrait_background_does_not_turn_blue() -> None:
    img = _load(BACKLIT)
    res = auto_calibrate(img)
    src = _background(img)
    out = _background(res.image)
    # OKLab b below about -0.015 on this wall reads as a blue cast
    assert out[2] > src[2] - 0.006
    assert res.params.wb_gains == (1.0, 1.0, 1.0)


def test_flash_party_photo_is_still_brightened() -> None:
    img = _load(FLASH)
    res = auto_calibrate(img)
    assert res.params.exposure_ev > 1.0
