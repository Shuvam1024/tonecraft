from __future__ import annotations

import numpy as np
import pytest

from tonecraft import samples
from tonecraft.color import COLORCHECKER_SRGB, oklab_to_oklch, skin_weight, srgb_to_oklab
from tonecraft.cube import apply
from tonecraft.mixer import BAND_NAMES, BandShift, Mix, SplitTone, apply_mix


@pytest.fixture(scope="module")
def img():
    return samples.landscape(80, 120, seed=1)


def lab(x):
    return srgb_to_oklab(np.clip(x, 0, 1))


def test_identity(img):
    assert Mix().is_identity()
    assert np.allclose(apply_mix(img, Mix()), np.clip(img, 0, 1))


def test_warmth_and_tint(img):
    warm = Mix(warmth=0.5)(img)
    cool = Mix(warmth=-0.5)(img)
    assert lab(warm)[..., 2].mean() > lab(img)[..., 2].mean() > lab(cool)[..., 2].mean()
    magenta = Mix(tint=0.5)(img)
    assert lab(magenta)[..., 1].mean() > lab(img)[..., 1].mean()


def test_exposure_and_contrast(img):
    assert Mix(exposure=0.7)(img).mean() > img.mean()
    ramp = np.linspace(0, 1, 64)[:, None].repeat(3, axis=1)
    hi = lab(Mix(contrast=0.6)(ramp))[:, 0]
    lo = lab(Mix(contrast=-0.6)(ramp))[:, 0]
    assert np.all(np.diff(hi) >= -1e-6) and np.all(np.diff(lo) >= -1e-6)
    assert np.ptp(hi[16:48]) > np.ptp(lab(ramp)[16:48, 0]) > np.ptp(lo[16:48])


def test_saturation_and_vibrance(img):
    gray = Mix(saturation=-1.0)(img)
    assert np.hypot(lab(gray)[..., 1], lab(gray)[..., 2]).max() < 0.01
    vib = Mix(vibrance=0.6)(img)
    c0 = np.hypot(lab(img)[..., 1], lab(img)[..., 2])
    c1 = np.hypot(lab(vib)[..., 1], lab(vib)[..., 2])
    assert c1.mean() > c0.mean()


def test_band_shift_is_selective():
    probe = COLORCHECKER_SRGB
    out = Mix(bands={"blues": BandShift(hue=-25, chroma=1.4)})(probe)
    h0 = oklab_to_oklch(lab(probe))
    h1 = oklab_to_oklch(lab(out))
    blue = 12  # "Blue" patch
    red = 14  # "Red" patch
    assert abs(h1[blue, 2] - h0[blue, 2]) > 8
    assert abs(h1[red, 2] - h0[red, 2]) < 1.0
    neutrals = slice(18, 24)
    assert np.abs(out[neutrals] - probe[neutrals]).max() < 0.01


def test_skin_band_and_skin_protection():
    face = samples.portrait(80, 120, seed=1)
    sk = skin_weight(lab(face)) > 0.8
    out = Mix(bands={"skin": BandShift(chroma=1.5)})(face)
    assert np.hypot(*lab(out)[sk][:, 1:].T).mean() > np.hypot(*lab(face)[sk][:, 1:].T).mean()
    strong = Mix(warmth=-0.8, saturation=0.5)
    raw = strong(face)
    held = Mix(warmth=-0.8, saturation=0.5, skin_protect=1.0)(face)
    d_raw = np.abs(lab(raw)[sk][:, 1:] - lab(face)[sk][:, 1:]).mean()
    d_held = np.abs(lab(held)[sk][:, 1:] - lab(face)[sk][:, 1:]).mean()
    assert d_held < 0.5 * d_raw


def test_split_toning(img):
    ramp = np.linspace(0.05, 0.95, 32)[:, None].repeat(3, axis=1)
    out = Mix(
        split=SplitTone(shadow_hue=220, shadow_amount=1.0, highlight_hue=70, highlight_amount=1.0)
    )(ramp)
    lab_out = lab(out)
    assert lab_out[2, 2] < -0.01  # cool shadows
    assert lab_out[-3, 2] > 0.01  # warm highlights


def test_round_trip_and_with_band():
    m = Mix(warmth=0.2, skin_protect=0.4, split=SplitTone(shadow_amount=0.3)).with_band(
        "greens", hue=10
    )
    assert Mix.from_dict(m.to_dict()) == m
    assert Mix.from_dict(None) == Mix()
    assert m.bands["greens"].hue == 10


def test_validation():
    with pytest.raises(ValueError):
        Mix(bands={"teal": BandShift()})
    with pytest.raises(ValueError):
        Mix(skin_protect=2)
    assert "skin" in BAND_NAMES


def test_mix_bakes_into_lut():
    from tonecraft.cube import from_function

    m = Mix(contrast=0.3, vibrance=0.3, warmth=0.2).with_band("blues", hue=-10)
    lut = from_function(m, 33)
    probe = np.random.default_rng(1).random((500, 3))
    assert np.abs(apply(lut, probe) - m(probe)).mean() < 0.01
