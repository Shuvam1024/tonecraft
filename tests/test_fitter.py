from __future__ import annotations

import numpy as np
import pytest

from tonecraft import cube, fitter, samples, transfer


def warm_contrast(rgb):
    out = 0.5 + (rgb - 0.5) * 1.2
    out = out * np.array([1.06, 1.0, 0.9])
    return np.clip(out, 0, 1)


@pytest.fixture(scope="module")
def pairs():
    x = transfer.sample_pixels(samples.calibration_set(80, 120), 20_000)
    return x, warm_contrast(x)


def test_trilinear_weight_matrix_matches_apply():
    rng = np.random.default_rng(0)
    lut = cube.Lut3D(np.clip(cube.lattice_coords(7) + rng.normal(0, 0.1, (7, 7, 7, 3)), 0, 1))
    x = rng.uniform(0, 1, size=(500, 3))
    w = fitter.trilinear_weights(x, 7)
    np.testing.assert_allclose(
        w @ lut.table.reshape(-1, 3), cube.apply_trilinear(lut, x), atol=1e-12
    )
    np.testing.assert_allclose(np.asarray(w.sum(axis=1)).ravel(), 1.0)


def test_laplacian_properties():
    lap = fitter.laplacian_3d(5)
    assert lap.shape == (125, 125)
    np.testing.assert_allclose(np.asarray(lap.sum(axis=1)).ravel(), 0.0, atol=1e-12)
    assert (lap - lap.T).count_nonzero() == 0
    # Linear functions have zero Laplacian in the interior.
    lin = cube.lattice_coords(5)[..., 0].reshape(-1)
    interior = (lap @ lin).reshape(5, 5, 5)[1:-1, 1:-1, 1:-1]
    np.testing.assert_allclose(interior, 0.0, atol=1e-12)


def test_identity_has_zero_curvature():
    assert fitter.curvature_energy(cube.identity(9).table) == pytest.approx(0.0, abs=1e-20)


def test_isotonic_regression():
    y = np.array([1.0, 3.0, 2.0, 4.0, 3.5, 5.0])
    out = fitter.isotonic_increasing(y)
    assert np.all(np.diff(out) >= 0)
    np.testing.assert_allclose(out, [1.0, 2.5, 2.5, 3.75, 3.75, 5.0])
    np.testing.assert_allclose(fitter.isotonic_increasing(np.arange(5.0)), np.arange(5.0))


def test_enforce_monotonic_fixes_gray_inversions():
    table = cube.lattice_coords(9).copy()
    # Introduce a solarization-like dip on the gray axis.
    for i, v in [(4, 0.2), (5, 0.25)]:
        table[i, i, i] = v
    assert np.any(np.diff(fitter.gray_axis_lightness(table)) < 0)
    fixed, n = fitter.enforce_neutral_monotonic(table)
    assert n > 0
    assert np.all(np.diff(fitter.gray_axis_lightness(fixed)) > 0)


def test_enforce_monotonic_noop_on_identity():
    fixed, n = fitter.enforce_neutral_monotonic(cube.identity(9).table)
    assert n == 0
    np.testing.assert_allclose(fixed, cube.identity(9).table, atol=1e-9)


@pytest.mark.parametrize("size", [9, 17, 33])
def test_lattice_fit_recovers_known_transform(pairs, size):
    x, y = pairs
    res = fitter.fit_lut(x, y, size=size, smoothness=0.05)
    assert res.lut.size == size
    assert res.rmse < 0.02
    probe = transfer.sample_pixels([samples.portrait(60, 90, seed=5)], 3000)
    err = np.abs(res.lut(probe) - warm_contrast(probe))
    assert np.mean(err) < 0.02


def test_identity_pairs_give_identity_lut():
    x = np.random.default_rng(1).uniform(0, 1, size=(5000, 3))
    res = fitter.fit_lut(x, x, size=17)
    np.testing.assert_allclose(res.lut.table, cube.identity(17).table, atol=2e-3)


def test_smoothness_reduces_curvature_energy(pairs):
    x, _ = pairs
    rng = np.random.default_rng(2)
    noisy = np.clip(warm_contrast(x) + rng.normal(0, 0.05, size=x.shape), 0, 1)
    rough = fitter.fit_lut(x, noisy, size=17, smoothness=0.0, monotonic=False)
    smooth = fitter.fit_lut(x, noisy, size=17, smoothness=0.5, monotonic=False)
    e_rough = fitter.curvature_energy(rough.lut.table)
    e_smooth = fitter.curvature_energy(smooth.lut.table)
    assert e_smooth < 0.1 * e_rough


def test_fit_keeps_gray_axis_monotonic_on_inverting_data():
    x = np.random.default_rng(3).uniform(0, 1, size=(8000, 3))
    y = np.clip(1.0 - x, 0, 1)  # a negative image inverts every tone
    res = fitter.fit_lut(x, y, size=17, smoothness=0.1)
    assert res.gray_corrections > 0
    assert np.all(np.diff(fitter.gray_axis_lightness(res.lut.table)) > 0)


def test_upsample_cubic_is_exact_for_affine_offsets():
    coarse = cube.from_function(lambda c: c * 0.8 + 0.1, 9).table
    fine = fitter.upsample_cubic(coarse, 33)
    np.testing.assert_allclose(fine, cube.lattice_coords(33) * 0.8 + 0.1, atol=1e-9)
    np.testing.assert_allclose(fitter.upsample_cubic(coarse, 9), coarse)


def test_size_65_uses_control_lattice(pairs):
    x, y = pairs
    res = fitter.fit_lut(x, y, size=65, smoothness=0.15)
    assert res.lut.size == 65
    assert res.rmse < 0.03


def test_rbf_fitter(pairs):
    x, y = pairs
    res = fitter.fit_lut(x, y, size=17, method="rbf")
    assert res.method == "rbf"
    assert res.rmse < 0.03


def test_neural_fitter_matches_lattice(pairs):
    pytest.importorskip("torch")
    x, y = pairs
    res = fitter.fit_lut(x[:5000], y[:5000], size=9, method="neural")
    assert res.method == "neural"
    assert res.rmse < 0.04


def test_fit_validation(pairs):
    x, y = pairs
    with pytest.raises(ValueError):
        fitter.fit_lut(x, y[:10])
    with pytest.raises(ValueError):
        fitter.fit_lut(x, y, smoothness=-1)
    with pytest.raises(ValueError):
        fitter.fit_lut(x, y, size=1)
    with pytest.raises(ValueError):
        fitter.fit_lut(x, y, method="spline")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        fitter.fit_lut(x, y, control_size=1)


def test_sample_weight_pulls_fit_towards_weighted_samples():
    rng = np.random.default_rng(4)
    x = rng.uniform(0, 1, size=(4000, 3))
    y = x.copy()
    near = np.linalg.norm(x - 0.5, axis=1) < 0.15
    y[near] = np.clip(x[near] + 0.2, 0, 1)
    probe = np.array([[0.5, 0.5, 0.5]])
    plain = fitter.fit_lut(x, y, size=9, smoothness=1.0, monotonic=False)
    weights = np.where(near, 20.0, 1.0)
    heavy = fitter.fit_lut(x, y, size=9, smoothness=1.0, monotonic=False, sample_weight=weights)
    assert heavy.lut(probe)[0, 0] > plain.lut(probe)[0, 0]
    with pytest.raises(ValueError):
        fitter.fit_lut(x, y, sample_weight=np.ones(3))
    with pytest.raises(ValueError):
        fitter.fit_lut(x, y, sample_weight=np.zeros(4000))
