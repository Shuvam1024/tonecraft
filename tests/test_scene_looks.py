from __future__ import annotations

import numpy as np
import pytest

from tonecraft import samples
from tonecraft.looks import LOOKS, look_function, look_lattice, render_look
from tonecraft.scene import analyze_scene, recommend_looks, skin_drift


@pytest.fixture(scope="module")
def scenes():
    return {
        "portrait": samples.portrait(150, 225, seed=1, skin_type=3),
        "landscape": samples.landscape(150, 225, seed=3),
        "neon": samples.neon(150, 225, seed=4),
    }


def test_at_least_six_curated_looks():
    assert len(LOOKS) >= 6
    for name in (
        "warm-portra",
        "clean-editorial",
        "moody-cinema",
        "crisp-velvia",
        "night-halation",
        "silver-mono",
    ):
        assert name in LOOKS and LOOKS[name].affinity


def test_analysis_features_are_bounded(scenes):
    for img in scenes.values():
        a = analyze_scene(img)
        for k, v in a.features().items():
            assert 0.0 <= v <= 1.0, k
        assert a.palette and a.harmony and a.mood
        assert 1500 <= a.cast_k <= 25000


def test_scene_detection(scenes):
    p = analyze_scene(scenes["portrait"])
    l_ = analyze_scene(scenes["landscape"])
    n = analyze_scene(scenes["neon"])
    assert p.portrait > 0.5 > l_.portrait
    assert n.night > 0.4 > p.night
    assert l_.sky + l_.foliage > p.sky + p.foliage


@pytest.mark.parametrize(
    ("scene", "expected"),
    [("portrait", "warm-portra"), ("landscape", "crisp-velvia"), ("neon", "night-halation")],
)
def test_recommender_picks_fitting_look(scenes, scene, expected):
    recs = recommend_looks(scenes[scene])
    assert recs[0].look == expected
    assert recs[0].reasons
    assert [r.score for r in recs] == sorted((r.score for r in recs), reverse=True)
    assert len(recs) == len(LOOKS)


def test_top_and_skin_safety(scenes):
    recs = recommend_looks(scenes["portrait"], top=2)
    assert len(recs) == 2
    assert recs[0].skin_de is not None and recs[0].skin_de < 5
    mono = skin_drift(scenes["portrait"], "silver-mono")
    assert mono is not None and mono > recs[0].skin_de
    assert skin_drift(np.full((40, 40, 3), 0.5), "warm-portra") is None


def test_look_lattice_matches_analytic_function():
    probe = np.random.default_rng(2).random((400, 3))
    from tonecraft.cube import apply

    for name in LOOKS:
        err = np.abs(apply(look_lattice(name), probe) - look_function(name)(probe)).mean()
        assert err < 0.01, name
    assert look_lattice("warm-portra") is look_lattice("warm-portra")  # cached


def test_render_look_strength_and_blend(scenes):
    img = scenes["landscape"]
    assert np.allclose(render_look(img, "crisp-velvia", strength=0.0), np.clip(img, 0, 1))
    a = render_look(img, "crisp-velvia")
    b = render_look(img, "silver-mono")
    mid = render_look(img, "crisp-velvia", blend_with="silver-mono", blend_weight=0.5)
    assert np.abs(mid - 0.5 * (a + b)).mean() < 0.02
    with pytest.raises(ValueError):
        look_function("kodachrome")
