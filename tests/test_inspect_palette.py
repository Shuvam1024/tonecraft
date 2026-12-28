from __future__ import annotations

import json

import numpy as np
import pytest

from tonecraft import cube, inspect, palette, presets


@pytest.fixture(scope="module")
def noisy_lut():
    rng = np.random.default_rng(0)
    return cube.Lut3D(np.clip(cube.lattice_coords(17) + rng.normal(0, 0.03, (17, 17, 17, 3)), 0, 1))


def test_identity_report_is_clean():
    rep = inspect.inspect_lut(cube.identity(33))
    assert rep.verdict == "healthy"
    assert rep.banding_risk == 0.0
    assert rep.curvature_rms == pytest.approx(0.0, abs=1e-9)
    assert rep.gradient_energy == pytest.approx(0.0, abs=1e-12)
    assert rep.gray_reversals == 0
    assert rep.clipped_fraction == 0.0
    assert rep.colorchecker_de_max < 1e-6
    assert rep.skin_de_max < 1e-6
    assert rep.gray_tint < 1e-6
    assert rep.lightness_reversal_fraction == 0.0
    assert not rep.warnings


def test_noisy_lut_is_flagged(noisy_lut):
    rep = inspect.inspect_lut(noisy_lut)
    assert rep.verdict == "risky"
    assert rep.banding_risk > 60
    assert rep.curvature_rms > 10


def test_smoothing_lowers_banding_risk(noisy_lut):
    from scipy import ndimage

    offset = noisy_lut.table - cube.lattice_coords(17)
    smooth = ndimage.gaussian_filter(offset, sigma=(2, 2, 2, 0))
    smoothed = cube.Lut3D(np.clip(cube.lattice_coords(17) + smooth, 0, 1))
    a, b = inspect.inspect_lut(noisy_lut), inspect.inspect_lut(smoothed)
    assert b.curvature_rms < 0.2 * a.curvature_rms
    assert b.banding_risk < a.banding_risk


def test_inverted_lut_reports_reversals():
    neg = cube.from_function(lambda x: 1.0 - x, 17)
    rep = inspect.inspect_lut(neg)
    assert rep.gray_reversals > 100
    assert rep.lightness_reversal_fraction > 0.9
    assert rep.verdict == "risky"


def test_clipping_detected():
    hot = cube.from_function(lambda x: np.clip(x * 2.0, 0, 1), 17)
    rep = inspect.inspect_lut(hot)
    assert rep.clipped_fraction > 0.4
    assert any("clip" in w for w in rep.warnings)


def test_split_toning_detects_warm_highlights_and_cool_shadows():
    def tint(x):
        lum = x.mean(axis=-1, keepdims=True)
        warm = np.array([0.06, 0.0, -0.06]) * lum
        cool = np.array([-0.04, 0.0, 0.05]) * (1 - lum)
        return np.clip(x + warm + cool, 0, 1)

    rep = inspect.inspect_lut(cube.from_function(tint, 17))
    hi, lo = rep.split_toning["highlights"], rep.split_toning["shadows"]
    assert hi.b > 0.005 and hi.chroma > 0.01  # warm/yellow-orange
    assert lo.b < 0 and lo.chroma > 0.005  # blue
    assert 0 <= hi.hue_deg < 120


def test_tone_curve_and_report_serialization():
    rep = inspect.inspect_lut(presets.preset_lut("crisp-velvia", 17))
    assert len(rep.tone_curve) == 33
    ins = [p[0] for p in rep.tone_curve]
    assert ins == sorted(ins)
    d = json.loads(rep.to_json())
    assert d["verdict"] == rep.verdict
    assert set(d["colorchecker_de"]) and len(d["skin_de"]) == 12
    text = rep.format_text()
    assert "banding risk" in text and "Split toning" in text


def test_colorchecker_de_reflects_strength():
    lut = presets.preset_lut("crisp-velvia", 17)
    full = inspect.inspect_lut(lut).colorchecker_de_mean
    half = inspect.inspect_lut(cube.mix(lut, 0.5)).colorchecker_de_mean
    assert 0 < half < full


def test_non_unit_domain_is_normalized():
    lut = cube.Lut3D(cube.lattice_coords(9) * 2.0, domain_max=np.full(3, 2.0))
    rep = inspect.inspect_lut(lut)
    assert rep.colorchecker_de_max < 1e-6


# ---------------------------------------------------------------- palette


def test_kmeans_separates_clusters():
    rng = np.random.default_rng(0)
    pts = np.concatenate(
        [rng.normal(c, 0.01, size=(200, 3)) for c in ([0, 0, 0], [1, 1, 1], [0, 1, 0])]
    )
    centres, labels = palette.kmeans(pts, 3, seed=1)
    assert len(set(labels.tolist())) == 3
    found = sorted(map(tuple, np.round(centres, 1)))
    assert found == sorted([(0.0, 0.0, 0.0), (1.0, 1.0, 1.0), (0.0, 1.0, 0.0)])
    with pytest.raises(ValueError):
        palette.kmeans(pts, 0)
    with pytest.raises(ValueError):
        palette.kmeans(np.zeros((0, 3)), 2)


def test_kmeans_k_larger_than_points():
    centres, _ = palette.kmeans(np.array([[0.0, 0, 0], [1.0, 1, 1]]), 5)
    assert centres.shape[0] == 2


def test_extract_palette_weights_and_order():
    img = np.zeros((40, 40, 3))
    img[:, :30] = [0.9, 0.3, 0.1]
    img[:, 30:] = [0.1, 0.3, 0.9]
    pal = palette.extract_palette([img], n_colors=2)
    assert len(pal.colors) == 2
    assert pal.colors[0].weight == pytest.approx(0.75, abs=0.01)
    assert pal.colors[0].hex.startswith("#e")
    assert sum(c.weight for c in pal.colors) == pytest.approx(1.0)
    assert pal.to_dict()["harmony"] == pal.harmony


def test_extract_palette_accepts_pixel_array_and_rejects_empty():
    px = np.random.default_rng(1).uniform(0, 1, size=(1000, 3))
    assert len(palette.extract_palette(px, n_colors=4).colors) == 4
    with pytest.raises(ValueError):
        palette.extract_palette([])


@pytest.mark.parametrize(
    ("hues", "expected"),
    [
        ([], "neutral"),
        ([30.0, 45.0], "monochromatic"),
        ([20.0, 80.0], "analogous"),
        ([30.0, 210.0], "complementary"),
        ([0.0, 150.0, 210.0], "split-complementary"),
        ([0.0, 120.0, 240.0], "triadic"),
        ([0.0, 70.0, 150.0, 260.0], "diverse"),
        ([350.0, 10.0], "monochromatic"),
    ],
)
def test_classify_harmony(hues, expected):
    assert palette.classify_harmony(hues) == expected


def test_gray_image_palette_is_neutral():
    img = np.linspace(0, 1, 30)[:, None, None] * np.ones((30, 30, 3))
    assert palette.extract_palette([img]).harmony == "neutral"
