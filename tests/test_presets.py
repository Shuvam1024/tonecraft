from __future__ import annotations

import numpy as np
import pytest

from tonecraft import color, cube, fitter, inspect, presets


@pytest.mark.parametrize("name", list(presets.PRESETS))
def test_presets_are_valid_smooth_and_monotonic(name):
    lut = presets.preset_lut(name, 33)
    assert lut.size == 33 and lut.title == name
    assert lut.table.min() >= 0 and lut.table.max() <= 1
    rep = inspect.inspect_lut(lut)
    assert rep.gray_reversals == 0
    assert rep.banding_risk < 25
    assert rep.clipped_fraction < 0.05
    assert np.all(np.diff(fitter.gray_axis_lightness(lut.table)) > 0)


@pytest.mark.parametrize("name", list(presets.PRESETS))
def test_presets_change_the_image(name):
    rep = inspect.inspect_lut(presets.preset_lut(name, 17))
    assert rep.colorchecker_de_mean > 2.0


def test_presets_are_distinct():
    probe = color.COLORCHECKER_SRGB
    outs = {n: presets.preset_lut(n, 17)(probe) for n in presets.PRESETS}
    names = list(outs)
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            assert np.mean(color.delta_e_2000_srgb(outs[a], outs[b])) > 3.0


def test_silver_mono_is_monochrome():
    out = presets.preset_lut("silver-mono", 17)(color.COLORCHECKER_SRGB)
    lch = color.oklab_to_oklch(color.srgb_to_oklab(out))
    assert np.max(lch[:, 1]) < 0.012  # only faint toning


def test_warm_portra_is_skin_friendly_and_warm():
    rep = inspect.inspect_lut(presets.preset_lut("warm-portra", 17))
    assert rep.skin_de_mean < 5.0
    assert rep.split_toning["highlights"].b > 0.01


def test_night_halation_split_tone():
    rep = inspect.inspect_lut(presets.preset_lut("night-halation", 17))
    assert rep.split_toning["shadows"].a < 0  # teal/cyan
    assert rep.split_toning["highlights"].a > 0  # red/orange


def test_crisp_velvia_boosts_chroma():
    lut = presets.preset_lut("crisp-velvia", 17)
    c_in = color.oklab_to_oklch(color.srgb_to_oklab(color.COLORCHECKER_SRGB[:18]))[:, 1]
    c_out = color.oklab_to_oklch(color.srgb_to_oklab(lut(color.COLORCHECKER_SRGB[:18])))[:, 1]
    assert np.mean(c_out) > 1.1 * np.mean(c_in)


def test_tone_curve_endpoints_and_monotonic():
    t = np.linspace(0, 1, 101)
    out = presets.tone_curve(t, 2.5, pivot=0.45, lift=0.03, shoulder=0.97)
    assert out[0] == pytest.approx(0.03) and out[-1] == pytest.approx(0.97)
    assert np.all(np.diff(out) > 0)


def test_unknown_preset():
    with pytest.raises(ValueError):
        presets.preset_lut("kodachrome")


def test_preset_descriptions_cover_all():
    assert set(presets.PRESET_DESCRIPTIONS) == set(presets.PRESETS)


def test_preset_round_trips_through_cube(tmp_path):
    lut = presets.preset_lut("warm-portra", 17)
    back = cube.read_cube(cube.write_cube(lut, tmp_path / "p.cube"))
    np.testing.assert_allclose(back.table, lut.table, atol=1e-6)
