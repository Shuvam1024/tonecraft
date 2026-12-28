from __future__ import annotations

import json

import numpy as np
import pytest

from tonecraft import samples
from tonecraft.calibrate import apply_cast
from tonecraft.color import delta_e_2000_srgb
from tonecraft.figures import drifting_shoot
from tonecraft.harmonize import ShotCorrection, harmonize_shoot, measure_shot, shoot_spread


@pytest.fixture(scope="module")
def shoot():
    return drifting_shoot(5, 120, 180, kind="portrait")


def test_match_shoot_recovers_ground_truth(shoot):
    bases, shots, params = shoot
    truth = [apply_cast(b, params[0][0], params[0][1]) for b in bases]
    res = harmonize_shoot(shots, anchor_index=0)
    d0 = np.mean(
        [delta_e_2000_srgb(s, t).mean() for s, t in zip(shots[1:], truth[1:], strict=True)]
    )
    d1 = np.mean(
        [delta_e_2000_srgb(s, t).mean() for s, t in zip(res.images[1:], truth[1:], strict=True)]
    )
    assert d1 < 0.35 * d0


def test_anchor_is_untouched_and_spread_shrinks(shoot):
    _, shots, _ = shoot
    res = harmonize_shoot(shots, anchor_index=2)
    assert np.abs(res.images[2] - shots[2]).max() < 2e-3
    assert res.spread_after["exposure_std_ev"] < 0.3 * res.spread_before["exposure_std_ev"]
    assert res.spread_after["wb_cast_rms"] < 0.5 * res.spread_before["wb_cast_rms"]
    assert res.corrections[2].describe() == "already consistent"


def test_consensus_and_neutral_targets(shoot):
    _, shots, _ = shoot
    res = harmonize_shoot(shots)
    assert res.anchor_index is None
    assert res.spread_after["cct_std_k"] < res.spread_before["cct_std_k"]
    neutral = harmonize_shoot(shots, neutral=True)
    ccts = [measure_shot(im).cct for im in neutral.images]
    assert np.std(ccts) < res.spread_before["cct_std_k"]


def test_external_anchor(shoot):
    _, shots, _ = shoot
    res = harmonize_shoot(shots[1:], anchor_image=shots[0])
    assert len(res.images) == len(shots) - 1


def test_strength_zero_is_identity(shoot):
    _, shots, _ = shoot
    res = harmonize_shoot(shots, strength=0.0, refine=0)
    for a, b in zip(shots, res.images, strict=True):
        assert np.abs(a - b).max() < 3e-3


def test_correction_is_a_colour_function():
    c = ShotCorrection(wb_gains=(1.1, 1.0, 0.9), exposure_ev=0.3, chroma_scale=1.05)
    px = np.random.default_rng(0).random((50, 3))
    img = px.reshape(5, 10, 3)
    assert np.allclose(c(px), c(img).reshape(-1, 3))
    assert np.allclose(ShotCorrection()(px), px, atol=2e-3)


def test_report_and_serialization(shoot):
    _, shots, _ = shoot
    res = harmonize_shoot(shots, names=[f"f{i}" for i in range(len(shots))])
    assert res.report[0].startswith("f0:")
    assert "white-balance spread" in res.report[-1]
    json.dumps(res.to_dict())


def test_spread_of_identical_photos_is_zero():
    img = samples.landscape(80, 120, seed=1)
    s = shoot_spread([measure_shot(img), measure_shot(img.copy())])
    assert s["exposure_std_ev"] < 1e-9 and s["wb_cast_rms"] < 1e-9


def test_validation(shoot):
    _, shots, _ = shoot
    with pytest.raises(ValueError):
        harmonize_shoot([])
    with pytest.raises(ValueError):
        harmonize_shoot(shots, anchor_index=99)
    with pytest.raises(ValueError):
        harmonize_shoot(shots, strength=2)
