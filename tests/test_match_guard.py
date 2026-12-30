from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from tonecraft.color import srgb_to_oklab
from tonecraft.imageio import downscale, load_image
from tonecraft.recipe import Recipe, guarded_match_strength, learn_match

REAL = Path("/workspace/real-photo-tests/media-tools/tonecraft/in")


def _load(name: str) -> np.ndarray:
    path = REAL / name
    if not path.exists():
        pytest.skip("real-photo corpus not present")
    return load_image(path)


def _change(src: np.ndarray, lut: object, strength: float) -> float:
    base = downscale(src, 480)
    out = Recipe(match=lut, match_strength=strength).render(base)  # type: ignore[arg-type]
    return float(np.linalg.norm(srgb_to_oklab(out) - srgb_to_oklab(base), axis=2).mean())


def _guard(src_name: str, ref_name: str) -> tuple[np.ndarray, object, float]:
    src = _load(src_name)
    ref = _load(ref_name)
    lut = learn_match([src], [ref])
    return src, lut, guarded_match_strength(src, lut, 1.0)


@pytest.mark.parametrize(
    ("src", "ref"),
    [
        ("13_white_balance_problem_indoor_fuji_s9600.jpg", "12_indoor_cafe_canon_r10.jpg"),
        ("21_overcast_river_rayong_nikon_z6.jpg", "13_sunset_canon_r6ii.jpg"),
        (
            "01_headshot_woman_samsung_a750.jpg",
            "03_environmental_portrait_man_deep_skin_nikon_d3200.jpg",
        ),
    ],
)
def test_dissimilar_reference_match_is_eased(src: str, ref: str) -> None:
    img, lut, strength = _guard(src, ref)
    assert strength < 0.75
    assert _change(img, lut, strength) < 0.12


@pytest.mark.parametrize(
    ("src", "ref"),
    [
        ("12_indoor_cafe_canon_r10.jpg", "21_overcast_river_rayong_nikon_z6.jpg"),
        ("15_sunset_phone_huawei_pura80.jpg", "24_desert_sunset_ghadha_leica_m240.jpg"),
    ],
)
def test_similar_reference_match_keeps_full_strength(src: str, ref: str) -> None:
    _, _, strength = _guard(src, ref)
    assert strength == pytest.approx(1.0)


def test_guard_never_increases_requested_strength() -> None:
    src = _load("12_indoor_cafe_canon_r10.jpg")
    ref = _load("21_overcast_river_rayong_nikon_z6.jpg")
    lut = learn_match([src], [ref])
    assert guarded_match_strength(src, lut, 0.5) == pytest.approx(0.5)
