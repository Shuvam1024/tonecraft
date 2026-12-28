from __future__ import annotations

import numpy as np
import pytest

from tonecraft import cube, imageio, inspect, pipeline, samples


@pytest.fixture(scope="module")
def teal_ref():
    return samples.reference("teal-orange", 120, 180)


def opts(**kw):
    base = dict(size=17, max_samples=12_000, iterations=12)
    base.update(kw)
    return pipeline.ExtractOptions(**base)


def test_extract_from_neutral_source(teal_ref):
    res = pipeline.extract_lut(None, [teal_ref], opts())
    assert res.lut.size == 17
    assert res.transfer.swd_after < res.transfer.swd_before
    assert res.n_source_images == 7
    s = res.summary()
    assert s["size"] == 17 and s["method"] == "lattice"
    rep = inspect.inspect_lut(res.lut)
    assert rep.gray_reversals == 0
    assert rep.colorchecker_de_mean > 3.0  # it actually grades


def test_extract_moves_graded_image_towards_reference(teal_ref):
    from tonecraft.color import srgb_to_oklab
    from tonecraft.transfer import sample_pixels, sliced_wasserstein

    src = samples.landscape(120, 180, seed=4)
    res = pipeline.extract_lut([src], [teal_ref], opts(protect_skin=0.0))
    graded = cube.apply_image(res.lut, src)
    ref_lab = srgb_to_oklab(sample_pixels([teal_ref], 8000))
    d0 = sliced_wasserstein(srgb_to_oklab(sample_pixels([src], 8000)), ref_lab)
    d1 = sliced_wasserstein(srgb_to_oklab(sample_pixels([graded], 8000)), ref_lab)
    assert d1 < 0.6 * d0


def test_skin_protection_reduces_skin_delta_e(teal_ref):
    free = pipeline.extract_lut(None, [teal_ref], opts(protect_skin=0.0))
    safe = pipeline.extract_lut(None, [teal_ref], opts(protect_skin=0.9))
    de_free = inspect.inspect_lut(free.lut).skin_de_mean
    de_safe = inspect.inspect_lut(safe.lut).skin_de_mean
    assert de_safe < 0.6 * de_free


def test_smoothness_reduces_curvature(teal_ref):
    rough = pipeline.extract_lut(None, [teal_ref], opts(smoothness=0.0))
    smooth = pipeline.extract_lut(None, [teal_ref], opts(smoothness=0.5))
    assert (
        inspect.inspect_lut(smooth.lut).curvature_rms < inspect.inspect_lut(rough.lut).curvature_rms
    )


def test_moodboard_and_determinism(teal_ref):
    board = [teal_ref, samples.reference("moody-forest", 120, 180)]
    a = pipeline.extract_lut(None, board, opts(seed=3))
    b = pipeline.extract_lut(None, board, opts(seed=3))
    assert a.n_reference_images == 2
    np.testing.assert_array_equal(a.lut.table, b.lut.table)


def test_strength_zero_gives_near_identity(teal_ref):
    res = pipeline.extract_lut(None, [teal_ref], opts(luma_strength=0.0, chroma_strength=0.0))
    assert inspect.inspect_lut(res.lut).colorchecker_de_mean < 1.5


def test_requires_reference():
    with pytest.raises(ValueError):
        pipeline.extract_lut(None, [], opts())


def test_resolve_source_and_load_images(tmp_path):
    assert len(pipeline.resolve_source("neutral")) == 7
    assert len(pipeline.resolve_source(None)) == 7
    imageio.save_image(tmp_path / "a.png", samples.neon(50, 80))
    imageio.save_image(tmp_path / "b.jpg", samples.landscape(1000, 1600))
    imgs = pipeline.resolve_source(tmp_path)
    assert len(imgs) == 2
    assert max(imgs[1].shape[:2]) == pipeline.ANALYSIS_SIDE
