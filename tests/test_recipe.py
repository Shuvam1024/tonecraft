from __future__ import annotations

import numpy as np
import pytest

from tonecraft import samples
from tonecraft.calibrate import CalibrationParams, estimate_calibration
from tonecraft.color import delta_e_2000_srgb
from tonecraft.mixer import Mix
from tonecraft.recipe import Recipe, learn_match
from tonecraft.transfer import sample_pixels, sliced_wasserstein


@pytest.fixture(scope="module")
def img():
    return samples.portrait(100, 150, seed=2)


def test_empty_recipe_is_identity(img):
    assert np.allclose(Recipe().render(img), np.clip(img, 0, 1))
    assert Recipe().describe() == ["no changes"]


def test_render_matches_colour_path_without_local_contrast(img):
    auto = CalibrationParams((1.05, 1.0, 0.95), 0.2, 0.8, 0.1, 0.0, 0.05)
    r = Recipe(auto=auto, look="warm-portra", look_strength=0.7, mix=Mix(vibrance=0.2))
    # render bakes the chain into a lattice: perceptually identical to the exact colour path
    assert float(delta_e_2000_srgb(r.render(img), r.color(img)).mean()) < 0.5


def test_lut_export_reproduces_the_grade(img):
    auto, _, _ = estimate_calibration(img, local_contrast=False)
    r = Recipe(auto=auto, look="moody-cinema", mix=Mix(warmth=0.2).with_band("blues", hue=-10))
    lut = r.to_lut(33)
    from tonecraft.cube import apply_image

    de = delta_e_2000_srgb(apply_image(lut, img), r.render(img))
    assert float(de.mean()) < 1.0


def test_serialization_round_trip():
    r = Recipe(
        auto=CalibrationParams(exposure_ev=0.3),
        look="clean-editorial",
        blend_look="silver-mono",
        blend_weight=0.3,
        mix=Mix(contrast=0.2),
    )
    d = r.to_dict()
    assert d["match"] is False
    back = Recipe.from_dict(d)
    assert back == r
    assert "look clean-editorial + silver-mono (30%) x1.00" in r.describe()


def test_learned_match_moves_photo_towards_reference(img):
    from tonecraft.color import srgb_to_oklab

    ref = samples.reference("teal-orange", 100, 150)
    lut = learn_match([img], [ref], fast=True)
    out = Recipe(match=lut).render(img)
    r_lab = srgb_to_oklab(sample_pixels([ref], 6000))
    d0 = sliced_wasserstein(srgb_to_oklab(sample_pixels([img], 6000)), r_lab)
    d1 = sliced_wasserstein(srgb_to_oklab(sample_pixels([out], 6000)), r_lab)
    assert d1 < 0.7 * d0
    half = Recipe(match=lut, match_strength=0.5).render(img)
    assert np.abs(half - 0.5 * (out + np.clip(img, 0, 1))).mean() < 0.01
