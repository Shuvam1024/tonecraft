from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from tonecraft import imageio, samples

pillow_heif = pytest.importorskip("pillow_heif")

REAL = Path("/workspace/real-photo-tests/media-tools/tonecraft/in")


def _write_heif(path: Path, img: np.ndarray) -> None:
    from PIL import Image

    heif = pillow_heif.from_pillow(Image.fromarray(imageio.to_uint8(img), mode="RGB"))
    heif.save(path, quality=95)


@pytest.mark.parametrize("suffix", [".heic", ".heif"])
def test_heif_round_trip(tmp_path: Path, suffix: str) -> None:
    img = samples.colorchecker(48, 64)
    p = tmp_path / f"chart{suffix}"
    _write_heif(p, img)
    back = imageio.load_image(p)
    assert back.shape == img.shape
    assert float(np.abs(back - img).mean()) < 0.03


def test_decode_heif_bytes(tmp_path: Path) -> None:
    img = samples.colorchecker(48, 64)
    p = tmp_path / "chart.heic"
    _write_heif(p, img)
    back = imageio.decode_image(p.read_bytes())
    assert back.shape == img.shape


def test_list_images_includes_heif(tmp_path: Path) -> None:
    img = samples.colorchecker(16, 16)
    _write_heif(tmp_path / "a.heic", img)
    _write_heif(tmp_path / "b.HEIF", img)
    imageio.save_image(tmp_path / "c.jpg", img)
    assert [f.name for f in imageio.list_images(tmp_path)] == ["a.heic", "b.HEIF", "c.jpg"]


@pytest.mark.parametrize(
    "name",
    [
        "08_heic_purple_flower_macro_iphone11promax.heic",
        "09_heic_kitchen_iphone13promax.heic",
        "10_heif_street_reflection_nokia83.heif",
    ],
)
def test_real_iphone_heif_files_open(name: str) -> None:
    p = REAL / name
    if not p.exists():
        pytest.skip("real-photo corpus not present")
    img = imageio.load_image(p)
    assert img.ndim == 3 and img.shape[2] == 3
    assert img.dtype == np.float32
    assert float(img.std()) > 0.02
