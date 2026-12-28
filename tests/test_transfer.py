from __future__ import annotations

import numpy as np
import pytest

from tonecraft import color, samples, transfer


@pytest.fixture(scope="module")
def clouds():
    src = transfer.sample_pixels([samples.portrait(120, 180), samples.landscape(120, 180)], 20_000)
    ref = transfer.sample_pixels([samples.reference("teal-orange", 120, 180)], 20_000)
    return src, ref


def test_random_rotation_is_orthonormal():
    rng = np.random.default_rng(0)
    for _ in range(5):
        q = transfer.random_rotation(rng)
        np.testing.assert_allclose(q @ q.T, np.eye(3), atol=1e-12)


def test_match_1d_reproduces_target_quantiles():
    rng = np.random.default_rng(1)
    v = rng.normal(size=5000)
    t = rng.exponential(size=3000)
    m = transfer.match_1d(v, t)
    # Monotone (order preserving) and distributed like the target.
    order = np.argsort(v)
    assert np.all(np.diff(m[order]) >= -1e-12)
    np.testing.assert_allclose(
        np.quantile(m, [0.1, 0.5, 0.9]), np.quantile(t, [0.1, 0.5, 0.9]), rtol=0.02
    )


def test_sliced_ot_reduces_sliced_wasserstein(clouds):
    src, ref = clouds
    a = color.srgb_to_oklab(src)
    b = color.srgb_to_oklab(ref)
    before = transfer.sliced_wasserstein(a, b)
    moved = transfer.sliced_ot(a, b, iterations=20)
    after = transfer.sliced_wasserstein(moved, b)
    assert after < 0.25 * before


def test_sliced_ot_more_iterations_converge_further(clouds):
    src, ref = clouds
    a, b = color.srgb_to_oklab(src), color.srgb_to_oklab(ref)
    few = transfer.sliced_wasserstein(transfer.sliced_ot(a, b, iterations=2), b)
    many = transfer.sliced_wasserstein(transfer.sliced_ot(a, b, iterations=30), b)
    assert many < few


def test_sliced_ot_is_deterministic_under_seed(clouds):
    src, ref = clouds
    a, b = color.srgb_to_oklab(src), color.srgb_to_oklab(ref)
    np.testing.assert_array_equal(
        transfer.sliced_ot(a, b, 5, seed=3), transfer.sliced_ot(a, b, 5, seed=3)
    )
    assert not np.array_equal(
        transfer.sliced_ot(a, b, 5, seed=3), transfer.sliced_ot(a, b, 5, seed=4)
    )


def test_sliced_ot_identity_when_distributions_match(clouds):
    src, _ = clouds
    a = color.srgb_to_oklab(src)
    moved = transfer.sliced_ot(a, a.copy(), iterations=5)
    assert np.max(np.abs(moved - a)) < 1e-3


def test_sliced_ot_shape_validation():
    with pytest.raises(ValueError):
        transfer.sliced_ot(np.zeros((10, 3)), np.zeros((10, 2)))


def test_transfer_config_validation():
    with pytest.raises(ValueError):
        transfer.TransferConfig(iterations=0)
    with pytest.raises(ValueError):
        transfer.TransferConfig(relaxation=0)
    with pytest.raises(ValueError):
        transfer.TransferConfig(protect_skin=1.5)
    with pytest.raises(ValueError):
        transfer.TransferConfig(chroma_strength=-1)


def test_sample_pixels_balances_images():
    big = np.zeros((200, 200, 3))
    small = np.ones((20, 20, 3))
    s = transfer.sample_pixels([big, small], max_samples=800)
    assert s.shape == (800, 3)  # 400 sampled from the big image, all 400 of the small one
    assert (s[:, 0] == 1).sum() == 400
    with pytest.raises(ValueError):
        transfer.sample_pixels([])


def test_zero_strength_is_identity(clouds):
    src, ref = clouds
    res = transfer.transfer_colors(
        src, ref, transfer.TransferConfig(luma_strength=0, chroma_strength=0)
    )
    np.testing.assert_allclose(res.output_lab, res.source_lab)


def test_chroma_only_keeps_lightness(clouds):
    src, ref = clouds
    res = transfer.transfer_colors(src, ref, transfer.TransferConfig(luma_strength=0))
    np.testing.assert_allclose(res.output_lab[:, 0], res.source_lab[:, 0])
    assert np.abs(res.output_lab[:, 1:] - res.source_lab[:, 1:]).mean() > 1e-3


def test_skin_protection_reduces_skin_shift(clouds):
    src, ref = clouds
    free = transfer.transfer_colors(src, ref, transfer.TransferConfig(protect_skin=0.0))
    safe = transfer.transfer_colors(src, ref, transfer.TransferConfig(protect_skin=0.9))
    n = free.source_lab.shape[0]
    # Protection densifies the skin locus with extra samples appended after the originals.
    assert safe.source_lab.shape[0] > n
    np.testing.assert_allclose(safe.source_lab[:n], free.source_lab)
    skin = free.skin_weights > 0.6
    assert skin.sum() > 100
    s_out = safe.output_lab[:n]
    shift_free = np.linalg.norm(free.output_lab[skin] - free.source_lab[skin], axis=1).mean()
    shift_safe = np.linalg.norm(s_out[skin] - free.source_lab[skin], axis=1).mean()
    assert shift_safe < 0.4 * shift_free
    # Non-skin colours are transferred just as strongly.
    other = free.skin_weights < 0.01
    np.testing.assert_allclose(free.output_lab[other], s_out[other], atol=5e-3)


def test_skin_locus_samples_are_skin():
    s = transfer.skin_locus_samples(2000, seed=1)
    assert s.shape[0] > 1000
    w = color.skin_weight(color.srgb_to_oklab(s))
    assert np.median(w) > 0.5


def test_displacement_at_recovers_constant_field():
    rng = np.random.default_rng(2)
    src = rng.uniform(0, 1, size=(500, 3))
    delta = np.tile([0.1, -0.02, 0.03], (500, 1))
    q = rng.uniform(0, 1, size=(20, 3))
    np.testing.assert_allclose(transfer.displacement_at(q, src, delta), delta[:20], atol=1e-12)


def test_densify_can_be_disabled(clouds):
    src, ref = clouds
    res = transfer.transfer_colors(
        src, ref, transfer.TransferConfig(protect_skin=0.8, skin_densify=0.0, neutral_densify=0.0)
    )
    assert res.source_lab.shape[0] == src.shape[0]
    with pytest.raises(ValueError):
        transfer.TransferConfig(skin_densify=-0.1)


def test_output_srgb_is_clipped(clouds):
    src, ref = clouds
    res = transfer.transfer_colors(src, ref)
    out = res.output_srgb
    assert out.min() >= 0 and out.max() <= 1
    assert res.swd_after < res.swd_before


def test_neutral_densify_appends_gray_ramp(clouds):
    src, ref = clouds
    res = transfer.transfer_colors(src, ref, transfer.TransferConfig(neutral_densify=0.01))
    extra = res.source_lab[src.shape[0] :]
    assert extra.shape[0] == 200
    np.testing.assert_allclose(extra[:, 1:], 0.0, atol=1e-6)
    assert extra[0, 0] == pytest.approx(0.0, abs=1e-9)
    assert extra[-1, 0] == pytest.approx(1.0, abs=1e-6)


def test_tone_anchor_weight():
    w = transfer.tone_anchor_weight(np.array([0.0, 0.5, 1.0]), anchor=1.0)
    np.testing.assert_allclose(w, [0.0, 1.0, 0.0])
    np.testing.assert_allclose(transfer.tone_anchor_weight(np.array([0.0, 1.0]), 0.0), 1.0)
    with pytest.raises(ValueError):
        transfer.TransferConfig(anchor_tones=2.0)


def test_anchored_black_stays_dark(clouds):
    src, ref = clouds
    res = transfer.transfer_colors(src, ref)
    black = np.argmin(res.source_lab[:, 0])
    assert res.source_lab[black, 0] < 1e-6
    assert res.output_lab[black, 0] < 1e-6
