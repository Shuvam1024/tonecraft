from __future__ import annotations

from pathlib import Path

import pytest

from tonecraft.imageio import downscale, load_image
from tonecraft.scene import recommend_looks

REAL = Path("/workspace/real-photo-tests/media-tools/tonecraft/in")


def _reasons(name: str) -> str:
    path = REAL / name
    if not path.exists():
        pytest.skip("real-photo corpus not present")
    img = downscale(load_image(path), 600)
    recs = recommend_looks(img)
    return " | ".join(" ".join(r.reasons) for r in recs).lower()


NO_PEOPLE = [
    "01_food_banku_tilapia_iphone_x.jpg",
    "06_forest_redwoods_boardwalk_nikon_d7100.jpg",
    "13_sunset_canon_r6ii.jpg",
    "15_sunset_phone_huawei_pura80.jpg",
    "11_indoor_livingroom_nikon_d7200.jpg",
    "08_church_interior_ursula_munich_nikon_d750.jpg",
    "03_living_room_accra_nikon_d5200.jpg",
]


NO_SKY = [
    "04_underwater_barracuda_canon_g1x.jpg",
    "05_underwater_coral_gopro_gopro_hero9.jpg",
]


@pytest.mark.parametrize("name", NO_PEOPLE)
def test_reasons_do_not_claim_people_or_skin_without_people(name: str) -> None:
    text = _reasons(name)
    assert "people" not in text
    assert "skin" not in text


@pytest.mark.parametrize("name", NO_SKY)
def test_reasons_do_not_claim_sky_underwater(name: str) -> None:
    text = _reasons(name)
    assert "sky" not in text


def test_reasons_do_not_claim_foliage_when_only_sky_is_present() -> None:
    text = _reasons("01_blue_hour_skyline_nikon_d200.jpg")
    assert "foliage" not in text
    assert "sky" in text


def test_reasons_do_not_claim_sky_when_only_foliage_is_present() -> None:
    text = _reasons("02_macro_flower_geranium_pentax_k100d.jpg")
    assert "sky" not in text
    assert "foliage" in text
