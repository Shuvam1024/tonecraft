from __future__ import annotations

import numpy as np
import pytest

from tonecraft import color, imageio, samples


@pytest.mark.parametrize("name", samples.SCENES)
def test_scenes_shape_range_and_determinism(name):
    a = samples.scene(name, 60, 90, seed=3)
    b = samples.scene(name, 60, 90, seed=3)
    assert a.shape == (60, 90, 3)
    assert a.min() >= 0.0 and a.max() <= 1.0
    np.testing.assert_array_equal(a, b)
    assert a.std() > 0.03  # not a flat image


def test_scene_seed_changes_output():
    assert not np.array_equal(samples.landscape(40, 60, seed=0), samples.landscape(40, 60, seed=1))


def test_unknown_scene_and_reference():
    with pytest.raises(ValueError):
        samples.scene("beach")
    with pytest.raises(ValueError):
        samples.reference("bleach-bypass")
    with pytest.raises(ValueError):
        samples.portrait(40, 60, skin_type=7)


def test_portrait_contains_skin_pixels():
    img = samples.portrait(120, 180, skin_type=3)
    w = color.skin_weight(color.srgb_to_oklab(img.reshape(-1, 3)))
    assert (w > 0.5).mean() > 0.03


def test_teal_orange_reference_has_split_tone():
    ref = samples.reference("teal-orange", 80, 120)
    lab = color.srgb_to_oklab(ref.reshape(-1, 3))
    dark = lab[lab[:, 0] < 0.45]
    bright = lab[lab[:, 0] > 0.8]
    # Teal shadows (negative a and b), warm highlights (positive b).
    assert dark[:, 1].mean() < 0 and dark[:, 2].mean() < 0
    assert bright[:, 2].mean() > 0


@pytest.mark.parametrize("name", samples.REFERENCES)
def test_references_valid(name):
    ref = samples.reference(name, 40, 60)
    assert ref.shape == (40, 60, 3)
    assert ref.min() >= 0.0 and ref.max() <= 1.0


def test_calibration_set_covers_skin_and_foliage():
    imgs = samples.calibration_set(40, 60)
    assert len(imgs) == 7
    pix = np.concatenate([im.reshape(-1, 3) for im in imgs])
    lch = color.oklab_to_oklch(color.srgb_to_oklab(pix))
    chromatic = lch[lch[:, 1] > 0.04]
    hist, _ = np.histogram(chromatic[:, 2], bins=12, range=(0, 360))
    assert (hist > 0).sum() >= 8  # broad hue coverage


def test_image_round_trip(tmp_path):
    img = samples.colorchecker(40, 60)
    p = imageio.save_image(tmp_path / "x.png", img)
    back = imageio.load_image(p)
    assert back.dtype == np.float32
    np.testing.assert_allclose(back, np.round(img * 255) / 255, atol=1e-6)
    jp = imageio.save_image(tmp_path / "sub" / "x.jpg", img)
    assert jp.exists()


def test_load_16bit_grayscale(tmp_path):
    from PIL import Image

    arr = (np.linspace(0, 65535, 64 * 32).reshape(32, 64)).astype(np.uint16)
    Image.fromarray(arr).save(tmp_path / "g16.png")
    img = imageio.load_image(tmp_path / "g16.png")
    assert img.shape == (32, 64, 3)
    assert img.max() == pytest.approx(1.0, abs=1e-4)


def test_list_images(tmp_path):
    for name in ["b.jpg", "a.png", "notes.txt"]:
        (tmp_path / name).write_bytes(b"x")
    assert [p.name for p in imageio.list_images(tmp_path)] == ["a.png", "b.jpg"]
    assert imageio.list_images(tmp_path / "a.png")[0].name == "a.png"
    with pytest.raises(FileNotFoundError):
        imageio.list_images(tmp_path / "missing.jpg")
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(FileNotFoundError):
        imageio.list_images(empty)


def test_downscale():
    img = samples.landscape(100, 200)
    small = imageio.downscale(img, 50)
    assert small.shape == (25, 50, 3)
    assert imageio.downscale(img, 500).shape == img.shape
