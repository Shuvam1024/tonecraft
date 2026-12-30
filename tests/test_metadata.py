from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageCms

from tonecraft import imageio, samples

REAL = Path("/workspace/real-photo-tests/media-tools/tonecraft/in")


def _profile_bytes(created: object) -> bytes:
    data = ImageCms.ImageCmsProfile(created).tobytes()  # type: ignore[arg-type]
    assert data is not None
    return data


def _exif(orientation: int = 1, make: str = "TestCam") -> bytes:
    ex = Image.Exif()
    ex[0x010F] = make
    ex[0x0110] = "Model X"
    ex[0x0112] = orientation
    ex[0x8298] = "Someone"
    ex.get_ifd(0x8769)[0x829A] = 0.01
    return ex.tobytes()


def _save_jpeg(path: Path, img: np.ndarray, icc: bytes | None, exif: bytes | None) -> None:
    im = Image.fromarray(imageio.to_uint8(img), mode="RGB")
    kw: dict[str, object] = {"quality": 97}
    if icc is not None:
        kw["icc_profile"] = icc
    if exif is not None:
        kw["exif"] = exif
    im.save(path, **kw)


def _out_info(path: Path) -> tuple[str | None, Image.Exif]:
    with Image.open(path) as im:
        icc = im.info.get("icc_profile")
        desc = None
        if icc:
            desc = ImageCms.getProfileDescription(ImageCms.ImageCmsProfile(io.BytesIO(icc))).strip()
        return desc, im.getexif()


def test_jpeg_export_keeps_exif_and_writes_srgb_profile(tmp_path: Path) -> None:
    src = tmp_path / "in.jpg"
    _save_jpeg(
        src, samples.colorchecker(32, 48), _profile_bytes(ImageCms.createProfile("sRGB")), _exif()
    )
    loaded = imageio.read_image(src)
    dst = imageio.save_image(tmp_path / "out.jpg", loaded.image, metadata=loaded.metadata)
    desc, ex = _out_info(dst)
    assert desc is not None and "srgb" in desc.lower()
    assert ex.get(0x010F) == "TestCam"
    assert ex.get(0x0110) == "Model X"
    assert ex.get(0x8298) == "Someone"
    assert ex.get_ifd(0x8769).get(0x829A) == pytest.approx(0.01)


def test_rotated_source_gets_orientation_1(tmp_path: Path) -> None:
    src = tmp_path / "rot.jpg"
    _save_jpeg(src, samples.colorchecker(32, 48), None, _exif(orientation=6))
    loaded = imageio.read_image(src)
    assert loaded.image.shape[:2] == (48, 32)  # orientation applied to the pixels
    dst = imageio.save_image(tmp_path / "out.jpg", loaded.image, metadata=loaded.metadata)
    _, ex = _out_info(dst)
    assert ex.get(0x0112) == 1
    with Image.open(dst) as im:
        assert im.size == (32, 48)


def test_display_p3_is_converted_to_srgb_on_load(tmp_path: Path) -> None:
    # A saturated red in Display P3 is outside sRGB; stored numbers must change when converted.
    p3 = np.zeros((8, 8, 3), dtype=np.float32)
    p3[..., 0] = 0.9
    p3[..., 1] = 0.2
    src = tmp_path / "p3.jpg"
    profile = ImageCms.createProfile("sRGB")
    try:
        from PIL import ImageCms as cms

        p3_profile = cms.ImageCmsProfile(cms.createProfile("sRGB"))
    except Exception:  # pragma: no cover
        p3_profile = profile
    _save_jpeg(src, p3, None, None)
    plain = imageio.load_image(src)
    real = REAL / "01_food_banku_tilapia_iphone_x.jpg"
    if not real.exists():
        pytest.skip("real-photo corpus not present")
    converted = imageio.read_image(real)
    assert converted.metadata.source_profile is not None
    assert "p3" in converted.metadata.source_profile.lower()
    from PIL import ImageOps

    with Image.open(real) as raw:
        naive = np.asarray(ImageOps.exif_transpose(raw).convert("RGB"), dtype=np.float32) / 255.0
    # conversion from P3 to sRGB increases saturation of saturated colours
    assert float(np.abs(converted.image - naive).mean()) > 0.002
    del plain, p3_profile


def test_16bit_rgb_tiff_loads_with_more_than_8_bits(tmp_path: Path) -> None:
    ramp = np.linspace(0, 65535, 64 * 3, dtype=np.uint16).reshape(8, 8, 3)
    src = tmp_path / "rgb16.tif"
    im = Image.new("RGB", (8, 8))
    # write a genuine 16-bit RGB TIFF through Pillow's libtiff encoder

    data = ramp.astype("<u2").tobytes()
    im.frombytes(data, "raw", "RGB;16L")
    try:
        im.save(src)
    except Exception:
        pytest.skip("Pillow cannot write 16-bit RGB TIFF here")
    with Image.open(src) as chk:
        if tuple(chk.tag_v2.get(258, (8,))) != (16, 16, 16):
            pytest.skip("written TIFF is not 16-bit")
    loaded = imageio.read_image(src)
    assert loaded.metadata.bits == 16
    vals = np.unique(np.round(loaded.image * 65535).astype(int))
    assert vals.size > 64  # more levels than an 8-bit decode could hold along one channel


def test_16bit_tiff_export_stays_16bit(tmp_path: Path) -> None:
    real = REAL / "05_tiff16_office_interior_kolkata_unknown.tif"
    if not real.exists():
        pytest.skip("real-photo corpus not present")
    loaded = imageio.read_image(real)
    assert loaded.metadata.bits == 16
    dst = imageio.save_image(tmp_path / "out.tif", loaded.image, metadata=loaded.metadata)
    with Image.open(dst) as im:
        assert tuple(im.tag_v2.get(258)) == (16, 16, 16)
        assert im.info.get("icc_profile")
        assert im.getexif().get(0x010F, "").upper().startswith("NIKON")
    back = imageio.read_image(dst)
    assert float(np.abs(back.image - loaded.image).mean()) < 2e-4


def test_16bit_grayscale_tiff_stays_16bit_and_grayscale(tmp_path: Path) -> None:
    real = REAL / "04_tiff_group_koa_forest_unknown.tif"
    if not real.exists():
        pytest.skip("real-photo corpus not present")
    loaded = imageio.read_image(real)
    assert loaded.metadata.bits == 16 and loaded.metadata.grayscale
    dst = imageio.save_image(tmp_path / "g.tif", loaded.image, metadata=loaded.metadata)
    with Image.open(dst) as im:
        assert im.mode in {"I;16", "I;16B", "I"}


def test_png_export_keeps_profile(tmp_path: Path) -> None:
    src = tmp_path / "in.jpg"
    _save_jpeg(
        src, samples.colorchecker(16, 16), _profile_bytes(ImageCms.createProfile("sRGB")), _exif()
    )
    loaded = imageio.read_image(src)
    dst = imageio.save_image(tmp_path / "out.png", loaded.image, metadata=loaded.metadata)
    desc, ex = _out_info(dst)
    assert desc is not None
    assert ex.get(0x010F) == "TestCam"


def _run_cli(*args: str) -> None:
    from tonecraft.cli import main

    assert main(list(args)) == 0


def test_cli_auto_keeps_exif_and_profile(tmp_path: Path) -> None:
    src = tmp_path / "in.jpg"
    _save_jpeg(
        src, samples.colorchecker(32, 48), _profile_bytes(ImageCms.createProfile("sRGB")), _exif()
    )
    out = tmp_path / "out.jpg"
    _run_cli("auto", str(src), "--out", str(out))
    desc, ex = _out_info(out)
    assert desc is not None and "srgb" in desc.lower()
    assert ex.get(0x010F) == "TestCam"


def test_cli_match_shoot_keeps_metadata(tmp_path: Path) -> None:
    folder = tmp_path / "shoot"
    folder.mkdir()
    for name in ("a.jpg", "b.jpg"):
        _save_jpeg(
            folder / name,
            samples.colorchecker(32, 48),
            _profile_bytes(ImageCms.createProfile("sRGB")),
            _exif(make=name),
        )
    out = tmp_path / "matched"
    _run_cli("match-shoot", str(folder), "--out", str(out))
    files = sorted(out.glob("*.jpg"))
    assert len(files) == 2
    for f in files:
        desc, ex = _out_info(f)
        assert desc is not None
        assert ex.get(0x010F) in {"a.jpg", "b.jpg"}


def test_cli_heic_output_is_written_as_jpeg(tmp_path: Path) -> None:
    pillow_heif = pytest.importorskip("pillow_heif")
    src = tmp_path / "phone.heic"
    heif = pillow_heif.from_pillow(
        Image.fromarray(imageio.to_uint8(samples.colorchecker(32, 48)), mode="RGB")
    )
    heif.save(src, quality=95)
    out = tmp_path / "result"
    _run_cli("auto", str(src), "--out", str(out))
    written = sorted(p.name for p in out.iterdir())
    assert written == ["phone_tonecraft.jpg"]


def test_cli_16bit_tiff_output_stays_16bit(tmp_path: Path) -> None:
    real = REAL / "05_tiff16_office_interior_kolkata_unknown.tif"
    if not real.exists():
        pytest.skip("real-photo corpus not present")
    out = tmp_path / "out.tif"
    _run_cli("auto", str(real), "--out", str(out))
    with Image.open(out) as im:
        assert tuple(im.tag_v2.get(258)) == (16, 16, 16)


def test_rotated_export_updates_exif_pixel_dimensions(tmp_path: Path) -> None:
    src = tmp_path / "rot.jpg"
    ex = Image.Exif()
    ex[0x010F] = "TestCam"
    ex[0x0112] = 6
    ex.get_ifd(0x8769)[0xA002] = 48
    ex.get_ifd(0x8769)[0xA003] = 32
    _save_jpeg(src, samples.colorchecker(32, 48), None, ex.tobytes())
    loaded = imageio.read_image(src)
    assert loaded.image.shape[:2] == (48, 32)
    dst = imageio.save_image(tmp_path / "out.jpg", loaded.image, metadata=loaded.metadata)
    _, out_ex = _out_info(dst)
    ifd = out_ex.get_ifd(0x8769)
    assert (ifd.get(0xA002), ifd.get(0xA003)) == (32, 48)
