from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from tonecraft.calibrate import auto_calibrate, estimate_calibration
from tonecraft.color import srgb_to_oklab
from tonecraft.imageio import downscale, load_image

REAL = Path("/workspace/real-photo-tests/media-tools/tonecraft/in")
BARRACUDA = REAL / "04_underwater_barracuda_canon_g1x.jpg"
BLUE_HOUR = REAL / "01_blue_hour_skyline_nikon_d200.jpg"


def _load(path: Path) -> np.ndarray:
    if not path.exists():
        pytest.skip("real-photo corpus not present")
    return downscale(load_image(path), 800)


def _median_b(img: np.ndarray) -> float:
    return float(np.median(srgb_to_oklab(img)[..., 2]))


def test_deep_blue_underwater_cast_is_reduced() -> None:
    img = _load(BARRACUDA)
    res = auto_calibrate(img)
    # The source is strongly blue/purple (median b about -0.15). A useful correction
    # moves it well toward teal while leaving the water blue.
    assert _median_b(res.image) > _median_b(img) + 0.05
    assert res.params.wb_gains[2] < res.params.wb_gains[0]


def test_deep_blue_underwater_cast_is_not_neutralized_to_grey() -> None:
    img = _load(BARRACUDA)
    res = auto_calibrate(img)
    assert _median_b(res.image) < -0.03


def test_underwater_report_does_not_call_a_blue_cast_warm() -> None:
    img = _load(BARRACUDA)
    _, _, report = estimate_calibration(img)
    text = " ".join(report).lower()
    assert "warm" not in text


def test_underwater_correction_scales_with_strength() -> None:
    img = _load(BARRACUDA)
    half, _, _ = estimate_calibration(img, strength=0.5)
    full, _, _ = estimate_calibration(img, strength=1.0)
    assert half.wb_gains[2] > full.wb_gains[2]
    assert half.wb_gains[2] < 1.0


def test_blue_hour_skyline_is_unchanged_by_underwater_handling() -> None:
    img = _load(BLUE_HOUR)
    params, m, _ = estimate_calibration(img)
    assert m["wb_strength"] == pytest.approx(1.0)
    assert params.wb_gains[2] == pytest.approx(0.70, abs=0.03)
