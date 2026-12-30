from __future__ import annotations

import numpy as np
import pytest

from tonecraft import samples
from tonecraft.calibrate import (
    D65_CCT,
    CalibrationParams,
    apply_calibration,
    apply_cast,
    apply_color,
    apply_local_contrast,
    auto_calibrate,
    cct_of_linear_rgb,
    estimate_calibration,
    estimate_illuminant,
    mixed_light_score,
    skin_regions,
)
from tonecraft.color import COLORCHECKER_SRGB, delta_e_2000_srgb, srgb_to_oklab

TUNGSTEN = (1.35, 1.0, 0.62)
SHADE = (0.82, 1.0, 1.28)


@pytest.fixture(scope="module")
def checker():
    return samples.colorchecker(160, 240, seed=5)


def test_cct_of_white_is_d65():
    assert abs(cct_of_linear_rgb(np.ones(3)) - D65_CCT) < 30
    assert cct_of_linear_rgb(np.array(TUNGSTEN)) < 4500
    assert cct_of_linear_rgb(np.array(SHADE)) > 8000


def test_illuminant_estimate_tracks_casts(checker):
    e_t, info_t = estimate_illuminant(apply_cast(checker, TUNGSTEN))
    e_s, info_s = estimate_illuminant(apply_cast(checker, SHADE))
    assert abs(e_t.mean() - 1) < 1e-9
    assert e_t[0] > e_t[2] and e_s[2] > e_s[0]
    assert info_t["cct"] < 5000 < info_s["cct"]


def test_identity_params_are_identity(checker):
    out = apply_calibration(checker, CalibrationParams())
    assert np.abs(out - checker).max() < 2e-3


@pytest.mark.parametrize("gains", [TUNGSTEN, SHADE, (0.92, 1.12, 0.9)])
def test_auto_removes_cast_on_neutral_patches(checker, gains):
    bad = apply_cast(checker, gains)
    res = auto_calibrate(bad, local_contrast=False)
    neutrals = slice(18, 24)
    before = np.hypot(
        *srgb_to_oklab(apply_color(COLORCHECKER_SRGB[neutrals], CalibrationParams(wb_gains=gains)))[
            :, 1:
        ].T
    )
    after = np.hypot(
        *srgb_to_oklab(
            apply_color(
                COLORCHECKER_SRGB[neutrals],
                CalibrationParams(wb_gains=tuple(np.array(gains) * res.params.wb_gains)),
            )
        )[:, 1:].T
    )
    assert after.mean() < 0.5 * before.mean()


def test_auto_is_consistent_across_camera_errors(checker):
    ref = auto_calibrate(checker).image
    for gains, ev in ((TUNGSTEN, -0.8), (SHADE, 0.5)):
        bad = apply_cast(checker, gains, ev)
        d0 = float(delta_e_2000_srgb(bad, checker).mean())
        d1 = float(delta_e_2000_srgb(auto_calibrate(bad).image, ref).mean())
        assert d1 < 0.75 * d0


def test_underexposed_photo_is_brightened():
    img = samples.landscape(120, 180, seed=2)
    dark = apply_cast(img, (1, 1, 1), -1.2)
    res = auto_calibrate(dark)
    assert res.params.exposure_ev > 0.5
    assert res.image.mean() > dark.mean() + 0.05
    assert any("Brightened" in line for line in res.report)


def test_low_key_night_scene_keeps_its_mood():
    neon = samples.neon(160, 240, seed=4)
    res = auto_calibrate(neon)
    assert res.params.exposure_ev < 1.0
    assert srgb_to_oklab(res.image)[..., 0].mean() < 0.5


def test_highlights_are_protected_not_clipped():
    img = apply_cast(samples.landscape(120, 180, seed=1), (1, 1, 1), 0.9)
    res = auto_calibrate(img)
    if res.params.highlight_knee < 1:
        assert any("highlights" in line for line in res.report)
    assert np.mean(res.image.max(axis=-1) >= 0.999) <= np.mean(img.max(axis=-1) >= 0.999) + 0.01


def test_warm_scene_guard_keeps_golden_light():
    golden = samples.landscape(160, 240, seed=3)
    assert mixed_light_score(golden) > 0.5
    b0 = srgb_to_oklab(golden)[..., 2].mean()
    guarded = apply_calibration(golden, estimate_calibration(golden)[0])
    plain = apply_calibration(golden, estimate_calibration(golden, warm_guard=False)[0])
    assert srgb_to_oklab(guarded)[..., 2].mean() > srgb_to_oklab(plain)[..., 2].mean()
    assert srgb_to_oklab(guarded)[..., 2].mean() > 0.7 * b0


def test_skin_regions_separate_portraits_from_warm_scenes():
    frac_p, blob_p = skin_regions(samples.portrait(200, 300, seed=1))
    frac_l, blob_l = skin_regions(samples.landscape(200, 300, seed=1))
    assert frac_p > frac_l and blob_p > blob_l
    assert blob_p > 0.05


def test_portrait_skin_stays_skin_after_auto():
    from tonecraft.color import skin_weight

    img = apply_cast(samples.portrait(160, 240, seed=2), SHADE, -0.5)
    res = auto_calibrate(img)
    face = skin_weight(srgb_to_oklab(samples.portrait(160, 240, seed=2))) > 0.8
    assert skin_weight(srgb_to_oklab(res.image))[face].mean() > 0.5


def test_params_round_trip_and_scaling():
    p = CalibrationParams((1.1, 1.0, 0.9), 0.5, 0.75, 0.2, 0.3, 0.1)
    assert CalibrationParams.from_dict(p.to_dict()) == p
    z = p.scaled(0.0)
    assert z.wb_gains == (1.0, 1.0, 1.0) and z.exposure_ev == 0 and z.highlight_knee == 1.0
    half = p.scaled(0.5)
    assert half.exposure_ev == pytest.approx(0.25)


def test_strength_zero_changes_nothing(checker):
    params, _, _ = estimate_calibration(apply_cast(checker, TUNGSTEN), strength=0.0)
    assert params.exposure_ev == 0 and np.allclose(params.wb_gains, 1.0, atol=1e-6)


def test_apply_color_works_on_any_shape():
    p = CalibrationParams((1.2, 1.0, 0.8), 0.3, 0.8, 0.1, 0.0, 0.1)
    flat = apply_color(COLORCHECKER_SRGB, p)
    grid = apply_color(COLORCHECKER_SRGB.reshape(4, 6, 3), p)
    assert np.allclose(flat, grid.reshape(-1, 3))


def test_validation():
    with pytest.raises(ValueError):
        estimate_calibration(np.zeros((10, 10)))
    with pytest.raises(ValueError):
        estimate_calibration(np.zeros((10, 10, 3)), strength=5)


def test_result_serializes():
    import json

    res = auto_calibrate(samples.portrait(80, 120, seed=1))
    d = json.loads(json.dumps(res.to_dict()))
    assert d["report"] and "wb_gains" in d["params"]


def test_local_contrast_banded_matches_full_frame():
    """Band-wise local contrast (bounded memory on large camera JPEGs) is exact."""
    from scipy import ndimage

    from tonecraft.calibrate import luminance
    from tonecraft.color import srgb_to_linear

    rng = np.random.default_rng(7)
    img = rng.random((700, 520, 3)).astype(np.float32)
    img = np.clip(img * 0.4 + np.linspace(0.1, 0.6, 520, dtype=np.float32)[None, :, None], 0, 1)

    def reference(image, amount):
        rgb = np.clip(np.asarray(image, dtype=np.float64), 0.0, 1.0)
        lin = srgb_to_linear(rgb)
        y = np.maximum(luminance(lin), 1e-6)
        lum = np.cbrt(y)
        sigma = max(2.0, 0.015 * max(rgb.shape[:2]))
        small = max(1, int(sigma // 4))
        coarse = ndimage.gaussian_filter(lum[::small, ::small], sigma=sigma / small, mode="reflect")
        zoom = (lum.shape[0] / coarse.shape[0], lum.shape[1] / coarse.shape[1])
        blur = ndimage.zoom(coarse, zoom, order=1, mode="nearest")[: lum.shape[0], : lum.shape[1]]
        if blur.shape != lum.shape:
            blur = np.pad(
                blur,
                [(0, lum.shape[0] - blur.shape[0]), (0, lum.shape[1] - blur.shape[1])],
                mode="edge",
            )
        detail = np.tanh((lum - blur) / 0.08) * 0.08
        mid = 1.0 - (2.0 * lum - 1.0) ** 4
        new_l = np.clip(lum + amount * detail * mid, 0.0, 1.0)
        lin = lin * ((new_l / lum) ** 3)[..., None]
        from tonecraft.color import linear_to_srgb as _l2s

        return np.clip(_l2s(np.clip(lin, 0.0, 1.0)), 0.0, 1.0)

    for amount in (0.12, 0.45):
        ref = reference(img, amount)
        for rows in (37, 256, 5000):
            got = apply_local_contrast(img, amount, chunk_rows=rows)
            assert np.abs(got - ref).max() < 1e-12


def _high_key_fog(h: int = 240, w: int = 360) -> np.ndarray:
    """A synthetic high-key scene: bright fog with a few darker trees."""
    yy, xx = np.mgrid[0:h, 0:w]
    base = 0.90 + 0.04 * np.sin(xx / 40.0) + 0.03 * np.cos(yy / 30.0)
    img = np.stack([base, base * 0.99, base * 0.97], axis=-1)
    img[160:, 40:70] *= 0.45
    img[140:, 250:290] *= 0.50
    return np.clip(img, 0.0, 1.0).astype(np.float32)


def test_high_key_scene_is_not_pulled_down_to_grey():
    img = _high_key_fog()
    res = auto_calibrate(img)
    assert res.params.exposure_ev >= -0.5 - 1e-6
    assert float(res.image.mean()) > 0.85 * float(img.mean())


def _sunset_scene(h: int = 240, w: int = 360) -> np.ndarray:
    """A synthetic sunset: orange sky, a low sun and a dark foreground."""
    img = np.zeros((h, w, 3))
    top = np.array([0.55, 0.22, 0.08])
    mid = np.array([0.95, 0.45, 0.12])
    hor = np.array([0.98, 0.62, 0.20])
    for i in range(h):
        t = i / h
        if t < 0.45:
            c = top * (1 - t / 0.45) + mid * (t / 0.45)
        elif t < 0.62:
            c = mid * (1 - (t - 0.45) / 0.17) + hor * ((t - 0.45) / 0.17)
        else:
            c = np.array([0.08, 0.04, 0.03])
        img[i] = c
    yy, xx = np.mgrid[0:h, 0:w]
    sun = ((yy - 0.55 * h) ** 2 + (xx - 0.62 * w) ** 2) < (0.06 * h) ** 2
    img[sun] = [1.0, 0.85, 0.45]
    img[int(0.62 * h) :, : int(0.25 * w)] = [0.05, 0.03, 0.02]
    return img.astype(np.float32)


def _campfire_scene(h: int = 240, w: int = 360) -> np.ndarray:
    """A synthetic campfire: orange flames on a nearly black background."""
    img = np.zeros((h, w, 3)) + 0.01
    yy, xx = np.mgrid[0:h, 0:w]
    d = np.sqrt(((yy - 0.55 * h) / (0.28 * h)) ** 2 + ((xx - 0.5 * w) / (0.16 * w)) ** 2)
    core = np.clip(1 - d, 0, 1)
    img[..., 0] = np.clip(0.02 + 1.0 * core, 0, 1)
    img[..., 1] = np.clip(0.01 + 0.55 * core**1.4, 0, 1)
    img[..., 2] = np.clip(0.005 + 0.08 * core**2, 0, 1)
    return img.astype(np.float32)


def test_sunset_keeps_its_warm_colour():
    img = _sunset_scene()
    res = auto_calibrate(img)
    before = float(srgb_to_oklab(img)[..., 2].mean())
    after = float(srgb_to_oklab(res.image)[..., 2].mean())
    assert before > 0.05
    assert after > 0.7 * before
    assert res.params.exposure_ev <= 0.5 + 1e-6


def test_campfire_flames_stay_orange():
    img = _campfire_scene()
    res = auto_calibrate(img)
    before = float(srgb_to_oklab(img)[..., 2].mean())
    after = float(srgb_to_oklab(res.image)[..., 2].mean())
    assert before > 0.0
    assert after > 0.5 * before
    # the blue channel must not be pushed above red, which turns flames cyan
    assert float(res.image[..., 2].mean()) < float(res.image[..., 0].mean())


def test_warm_light_protection_is_monotonic_in_strength():
    # A partial strength must not neutralize more than the full strength does.
    for img in (_sunset_scene(), _campfire_scene()):
        full = auto_calibrate(img, strength=1.0).params.wb_gains
        assert full == (1.0, 1.0, 1.0)
        for s in (0.25, 0.5, 0.75):
            partial = auto_calibrate(img, strength=s).params.wb_gains
            assert max(abs(g - 1.0) for g in partial) <= 1e-6


def test_warm_light_protection_respects_disabled_warm_guard():
    img = _campfire_scene()
    guarded, _, _ = estimate_calibration(img)
    unguarded, _, _ = estimate_calibration(img, warm_guard=False)
    assert guarded.wb_gains == (1.0, 1.0, 1.0)
    assert unguarded.wb_gains[2] > 1.5


def test_warm_light_report_does_not_claim_partial_guard():
    res = auto_calibrate(_sunset_scene())
    assert not any("warm scene guard" in line for line in res.report)
