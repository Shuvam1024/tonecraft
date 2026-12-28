from __future__ import annotations

import numpy as np
import pytest

from tonecraft import color

SHARMA_PAIRS = [
    ((50.0000, 2.6772, -79.7751), (50.0000, 0.0000, -82.7485), 2.0425),
    ((50.0000, 3.1571, -77.2803), (50.0000, 0.0000, -82.7485), 2.8615),
    ((50.0000, 2.8361, -74.0200), (50.0000, 0.0000, -82.7485), 3.4412),
    ((50.0000, -1.3802, -84.2814), (50.0000, 0.0000, -82.7485), 1.0000),
    ((50.0000, -1.1848, -84.8006), (50.0000, 0.0000, -82.7485), 1.0000),
    ((50.0000, -0.9009, -85.5211), (50.0000, 0.0000, -82.7485), 1.0000),
    ((50.0000, 0.0000, 0.0000), (50.0000, -1.0000, 2.0000), 2.3669),
    ((50.0000, -1.0000, 2.0000), (50.0000, 0.0000, 0.0000), 2.3669),
    ((50.0000, 2.4900, -0.0010), (50.0000, -2.4900, 0.0009), 7.1792),
    ((50.0000, 2.4900, -0.0010), (50.0000, -2.4900, 0.0010), 7.1792),
    ((50.0000, 2.4900, -0.0010), (50.0000, -2.4900, 0.0011), 7.2195),
    ((50.0000, 2.4900, -0.0010), (50.0000, -2.4900, 0.0012), 7.2195),
    ((50.0000, -0.0010, 2.4900), (50.0000, 0.0009, -2.4900), 4.8045),
    ((50.0000, -0.0010, 2.4900), (50.0000, 0.0010, -2.4900), 4.8045),
    ((50.0000, -0.0010, 2.4900), (50.0000, 0.0011, -2.4900), 4.7461),
    ((50.0000, 2.5000, 0.0000), (50.0000, 0.0000, -2.5000), 4.3065),
    ((50.0000, 2.5000, 0.0000), (73.0000, 25.0000, -18.0000), 27.1492),
    ((50.0000, 2.5000, 0.0000), (61.0000, -5.0000, 29.0000), 22.8977),
    ((50.0000, 2.5000, 0.0000), (56.0000, -27.0000, -3.0000), 31.9030),
    ((50.0000, 2.5000, 0.0000), (58.0000, 24.0000, 15.0000), 19.4535),
    ((50.0000, 2.5000, 0.0000), (50.0000, 3.1736, 0.5854), 1.0000),
    ((50.0000, 2.5000, 0.0000), (50.0000, 3.2972, 0.0000), 1.0000),
    ((50.0000, 2.5000, 0.0000), (50.0000, 1.8634, 0.5757), 1.0000),
    ((50.0000, 2.5000, 0.0000), (50.0000, 3.2592, 0.3350), 1.0000),
    ((60.2574, -34.0099, 36.2677), (60.4626, -34.1751, 39.4387), 1.2644),
    ((63.0109, -31.0961, -5.8663), (62.8187, -29.7946, -4.0864), 1.2630),
    ((61.2901, 3.7196, -5.3901), (61.4292, 2.2480, -4.9620), 1.8731),
    ((35.0831, -44.1164, 3.7933), (35.0232, -40.0716, 1.5901), 1.8645),
    ((22.7233, 20.0904, -46.6940), (23.0331, 14.9730, -42.5619), 2.0373),
    ((36.4612, 47.8580, 18.3852), (36.2715, 50.5065, 21.2231), 1.4146),
    ((90.8027, -2.0831, 1.4410), (91.1528, -1.6435, 0.0447), 1.4441),
    ((90.9257, -0.5406, -0.9208), (88.6381, -0.8985, -0.7239), 1.5381),
    ((6.7747, -0.2908, -2.4247), (5.8714, -0.0985, -2.2286), 0.6377),
    ((2.0776, 0.0795, -1.1350), (0.9033, -0.0636, -0.5514), 0.9082),
]


@pytest.mark.parametrize(("lab1", "lab2", "expected"), SHARMA_PAIRS)
def test_ciede2000_sharma_reference_pairs(lab1, lab2, expected):
    assert color.delta_e_2000(lab1, lab2) == pytest.approx(expected, abs=5e-5)


def test_ciede2000_vectorized_matches_scalar():
    a = np.array([p[0] for p in SHARMA_PAIRS])
    b = np.array([p[1] for p in SHARMA_PAIRS])
    expected = np.array([p[2] for p in SHARMA_PAIRS])
    np.testing.assert_allclose(color.delta_e_2000(a, b), expected, atol=5e-5)


def test_ciede2000_is_symmetric():
    rng = np.random.default_rng(0)
    a = rng.uniform([0, -80, -80], [100, 80, 80], size=(500, 3))
    b = rng.uniform([0, -80, -80], [100, 80, 80], size=(500, 3))
    np.testing.assert_allclose(color.delta_e_2000(a, b), color.delta_e_2000(b, a), atol=1e-9)


def test_ciede2000_identity_is_zero():
    lab = np.array([[50.0, 10.0, -20.0], [0.0, 0.0, 0.0], [100.0, 0.0, 0.0]])
    np.testing.assert_allclose(color.delta_e_2000(lab, lab), 0.0, atol=1e-12)


def test_srgb_transfer_round_trip():
    x = np.linspace(-0.2, 1.2, 1001)
    np.testing.assert_allclose(color.linear_to_srgb(color.srgb_to_linear(x)), x, atol=1e-12)


def test_srgb_transfer_known_values():
    assert color.srgb_to_linear(0.5) == pytest.approx(0.21404114, abs=1e-7)
    assert color.linear_to_srgb(0.0031308) == pytest.approx(0.04045, abs=1e-6)


def test_oklab_round_trip_precision():
    rng = np.random.default_rng(1)
    rgb = rng.uniform(0, 1, size=(10_000, 3))
    back = color.oklab_to_srgb(color.srgb_to_oklab(rgb))
    assert np.max(np.abs(back - rgb)) < 1e-10


def test_oklab_reference_values():
    # Reference values from Ottosson's OKLab post.
    white = color.srgb_to_oklab([1.0, 1.0, 1.0])
    np.testing.assert_allclose(white, [1.0, 0.0, 0.0], atol=1e-4)
    red = color.srgb_to_oklab([1.0, 0.0, 0.0])
    np.testing.assert_allclose(red, [0.627955, 0.224863, 0.125846], atol=1e-4)
    blue = color.srgb_to_oklab([0.0, 0.0, 1.0])
    np.testing.assert_allclose(blue, [0.452014, -0.032457, -0.311528], atol=1e-4)


def test_oklab_grays_have_zero_chroma():
    g = np.linspace(0, 1, 11)[:, None].repeat(3, axis=1)
    lab = color.srgb_to_oklab(g)
    assert np.max(np.abs(lab[:, 1:])) < 1e-6
    assert np.all(np.diff(lab[:, 0]) > 0)


def test_oklch_round_trip():
    rng = np.random.default_rng(2)
    lab = color.srgb_to_oklab(rng.uniform(0, 1, size=(1000, 3)))
    back = color.oklch_to_oklab(color.oklab_to_oklch(lab))
    np.testing.assert_allclose(back, lab, atol=1e-12)
    lch = color.oklab_to_oklch(lab)
    assert np.all((lch[:, 2] >= 0) & (lch[:, 2] < 360))


def test_cielab_round_trip_and_white():
    rng = np.random.default_rng(3)
    rgb = rng.uniform(0, 1, size=(2000, 3))
    np.testing.assert_allclose(color.lab_to_srgb(color.srgb_to_lab(rgb)), rgb, atol=1e-9)
    np.testing.assert_allclose(color.srgb_to_lab([1, 1, 1]), [100, 0, 0], atol=1e-4)
    np.testing.assert_allclose(color.srgb_to_lab([0, 0, 0]), [0, 0, 0], atol=1e-9)


def test_cielab_known_red():
    np.testing.assert_allclose(color.srgb_to_lab([1, 0, 0]), [53.24, 80.09, 67.20], atol=0.02)


def test_xyz_round_trip():
    rng = np.random.default_rng(4)
    lin = rng.uniform(0, 1, size=(100, 3))
    np.testing.assert_allclose(color.xyz_to_linear_srgb(color.linear_srgb_to_xyz(lin)), lin)


def test_relative_luminance():
    assert color.relative_luminance([1, 1, 1]) == pytest.approx(1.0, abs=1e-6)
    assert color.relative_luminance([0, 1, 0]) == pytest.approx(0.7151522)


def test_rejects_wrong_trailing_dimension():
    with pytest.raises(ValueError):
        color.srgb_to_oklab(np.zeros((4, 2)))


def test_colorchecker_targets():
    assert color.COLORCHECKER_SRGB.shape == (24, 3)
    assert len(color.COLORCHECKER_NAMES) == 24
    neutrals = color.COLORCHECKER_SRGB[18:]
    lab = color.srgb_to_lab(neutrals)
    assert np.all(np.diff(lab[:, 0]) < 0)
    assert np.max(np.abs(lab[:, 1:])) < 1.0


def test_skin_set_shape_and_order():
    assert color.SKIN_TONES_SRGB.shape == (12, 3)
    assert len(color.SKIN_NAMES) == 12
    lit_l = color.srgb_to_oklab(color.SKIN_TONES_SRGB[:6])[:, 0]
    assert np.all(np.diff(lit_l) < 0)


def test_skin_weight_high_on_skin_low_elsewhere():
    skin = color.skin_weight(color.srgb_to_oklab(color.SKIN_TONES_SRGB[:5]))
    assert np.all(skin > 0.5)
    others = np.array([[0.1, 0.3, 0.9], [0.1, 0.8, 0.2], [0.5, 0.5, 0.5], [0.9, 0.1, 0.8]])
    assert np.all(color.skin_weight(color.srgb_to_oklab(others)) < 0.1)


def test_skin_weight_gates_black_and_white():
    w = color.skin_weight(color.srgb_to_oklab([[0.02, 0.015, 0.01], [1.0, 1.0, 1.0]]))
    assert np.all(w < 0.05)


def test_skin_weight_is_smooth():
    # Small colour changes produce small weight changes (no hard mask edges).
    rng = np.random.default_rng(5)
    lab = color.srgb_to_oklab(rng.uniform(0, 1, size=(2000, 3)))
    w1 = color.skin_weight(lab)
    w2 = color.skin_weight(lab + 1e-4)
    assert np.max(np.abs(w1 - w2)) < 0.02


def test_to_hex():
    assert color.to_hex([[1, 0, 0], [0, 0.5, 1]]) == ["#ff0000", "#0080ff"]


def test_max_chroma_and_soft_gamut_map():
    rng = np.random.default_rng(7)
    lch = np.stack(
        [rng.uniform(0.2, 0.9, 500), rng.uniform(0, 0.4, 500), rng.uniform(0, 360, 500)], -1
    )
    lab = color.oklch_to_oklab(lch)
    mapped = color.soft_gamut_map(lab)
    rgb = color.oklab_to_srgb(mapped)
    assert rgb.min() > -1e-6 and rgb.max() < 1 + 1e-6
    out = color.oklab_to_oklch(mapped)
    np.testing.assert_allclose(out[:, 0], lch[:, 0], atol=1e-9)
    hue_err = (out[:, 2] - lch[:, 2] + 180) % 360 - 180
    assert np.max(np.abs(hue_err[out[:, 1] > 1e-3])) < 1e-6
    # In-gamut, low-chroma colours are untouched.
    gray = color.srgb_to_oklab([[0.4, 0.42, 0.45]])
    np.testing.assert_allclose(color.soft_gamut_map(gray), gray, atol=1e-12)
    with pytest.raises(ValueError):
        color.soft_gamut_map(lab, knee=1.0)
