"""Image loading and saving (float32 RGB in [0, 1])."""

from __future__ import annotations

import io
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageOps

IMAGE_EXTENSIONS: frozenset[str] = frozenset(
    {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp", ".bmp", ".heic", ".heif", ".hif"}
)
HEIF_EXTENSIONS: frozenset[str] = frozenset({".heic", ".heif", ".hif"})


def register_heif() -> bool:
    """Teach Pillow to read HEIC/HEIF (iPhone photos) when ``pillow-heif`` is installed."""
    try:
        import pillow_heif
    except ImportError:
        return False
    pillow_heif.register_heif_opener()
    return True


HEIF_AVAILABLE = register_heif()


def _check_heif_support(path: str | os.PathLike[str]) -> None:
    if not HEIF_AVAILABLE and Path(path).suffix.lower() in HEIF_EXTENSIONS:
        raise ValueError(
            f"{Path(path).name}: HEIC/HEIF support needs the optional pillow-heif package "
            '(install it with: pip install "tonecraft[heif]")'
        )


@dataclass(frozen=True)
class ImageMetadata:
    """What a source file carried besides its pixels, so an export can keep it.

    Attributes:
        exif: EXIF bytes with orientation reset to 1 (pixels are rotated on load), or ``None``.
        icc: ICC profile to embed on export. Pixels are converted to sRGB on load, so this is
            an sRGB profile whenever the source had any profile.
        bits: bits per channel of the source (8 or 16).
        grayscale: the source was a single-channel grayscale image.
        source_profile: description of the source ICC profile, if it had one.
        converted_to_srgb: the source profile was not sRGB and the pixels were converted.
    """

    exif: bytes | None = None
    icc: bytes | None = None
    bits: int = 8
    grayscale: bool = False
    source_profile: str | None = None
    converted_to_srgb: bool = False


@dataclass(frozen=True)
class LoadedImage:
    """Pixels plus the metadata needed to write them back faithfully."""

    image: NDArray[np.float32]
    metadata: ImageMetadata


def _srgb_profile_bytes() -> bytes:
    from PIL import ImageCms

    return ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()


def _profile_description(icc: bytes) -> str | None:
    from PIL import ImageCms

    try:
        profile = ImageCms.ImageCmsProfile(io.BytesIO(icc))
        return str(ImageCms.getProfileDescription(profile)).strip()
    except Exception:
        return None


def _is_srgb_description(desc: str | None) -> bool:
    if not desc:
        return False
    d = desc.lower()
    # "Display P3 Gamut with sRGB Transfer" is not sRGB, despite the name.
    if "p3" in d:
        return False
    return "srgb" in d


def _bits_and_layout(im: Image.Image) -> tuple[int, bool]:
    bits = 8
    samples = 3
    if im.format == "TIFF":
        bps = getattr(im, "tag_v2", {}).get(258)
        if bps:
            bits = int(max(bps)) if isinstance(bps, tuple) else int(bps)
        spp = getattr(im, "tag_v2", {}).get(277)
        if spp:
            samples = int(spp)
    gray = im.mode in {"I;16", "I;16B", "I;16L", "I", "L", "LA", "1"} or samples == 1
    if im.mode in {"I;16", "I;16B", "I;16L", "I"}:
        bits = 16
    return bits, gray


def _decode_pixels(im: Image.Image, bits: int) -> NDArray[np.float32]:
    """Decode to float RGB in [0, 1] without losing 16-bit precision."""
    if bits > 8 and im.mode == "RGB":
        raw = im.tobytes()
        count = im.size[0] * im.size[1] * 3
        if len(raw) == count * 2:
            rawmode = ""
            tiles = getattr(im, "tile", None)
            if tiles:
                rawmode = str(tiles[0][3][0])
            dtype = ">u2" if rawmode.endswith("B") else "<u2"
            arr = np.frombuffer(raw, dtype=dtype).reshape(im.size[1], im.size[0], 3)
            return (arr.astype(np.float32) / 65535.0).astype(np.float32)
    return _to_float(im)


def _apply_orientation(arr: NDArray[np.float32], orientation: int | None) -> NDArray[np.float32]:
    if orientation in (None, 0, 1):
        return arr
    ops = {
        2: lambda a: a[:, ::-1],
        3: lambda a: a[::-1, ::-1],
        4: lambda a: a[::-1],
        5: lambda a: np.swapaxes(a, 0, 1),
        6: lambda a: np.rot90(a, 3),
        7: lambda a: np.swapaxes(a, 0, 1)[:, ::-1][::-1],
        8: lambda a: np.rot90(a, 1),
    }
    fn = ops.get(int(orientation))
    return np.ascontiguousarray(fn(arr)) if fn else arr


def _update_exif_size(exif: bytes | None, width: int, height: int) -> bytes | None:
    """Set the EXIF pixel-dimension tags to the size actually written."""
    if not exif:
        return exif
    try:
        exif_obj = Image.Exif()
        exif_obj.load(exif)
        ifd = exif_obj.get_ifd(0x8769)
        changed = False
        if 0xA002 in ifd and ifd[0xA002] != width:
            ifd[0xA002] = width
            changed = True
        if 0xA003 in ifd and ifd[0xA003] != height:
            ifd[0xA003] = height
            changed = True
        return exif_obj.tobytes() if changed else exif
    except Exception:
        return exif


def _clean_exif(im: Image.Image) -> bytes | None:
    try:
        exif = im.getexif()
    except Exception:
        return None
    if not exif:
        return None
    if 0x0112 in exif or exif.get(0x0112) is not None:
        exif[0x0112] = 1
    # thumbnails show the unedited photo and can carry the old orientation
    exif.pop(0x0201, None)
    exif.pop(0x0202, None)
    try:
        return exif.tobytes()
    except Exception:
        return None


def _to_srgb(
    arr: NDArray[np.float32], icc: bytes | None
) -> tuple[NDArray[np.float32], bytes | None, str | None, bool]:
    """Convert pixels from the embedded profile to sRGB."""
    if not icc:
        return arr, None, None, False
    desc = _profile_description(icc)
    if desc is None:
        return arr, None, None, False
    if _is_srgb_description(desc):
        return arr, icc, desc, False
    from PIL import ImageCms

    try:
        src = ImageCms.ImageCmsProfile(io.BytesIO(icc))
        dst = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB"))
        if arr.dtype != np.float32:
            arr = arr.astype(np.float32)
        if not _has_sub_8bit_precision(arr):
            pil = Image.fromarray(to_uint8(arr), mode="RGB")
            out = ImageCms.profileToProfile(pil, src, dst, outputMode="RGB")
            conv = (np.asarray(out, dtype=np.float32) / 255.0).astype(np.float32)
        else:
            conv = _cms_16bit(arr, src, dst)
        return conv, _srgb_profile_bytes(), desc, True
    except Exception:
        # an unreadable profile: keep the pixels and do not claim a profile
        return arr, None, desc, False


def _has_sub_8bit_precision(arr: NDArray[np.floating]) -> bool:
    scaled = np.asarray(arr, dtype=np.float64) * 255.0
    return bool(np.any(np.abs(scaled - np.rint(scaled)) > 1e-3))


def _cms_16bit(arr: NDArray[np.float32], src: Any, dst: Any) -> NDArray[np.float32]:
    """Colour-manage 16-bit data through an 8-bit transform plus the residual, to limit banding."""
    from PIL import ImageCms

    base = to_uint8(arr)
    pil = Image.fromarray(base, mode="RGB")
    out = np.asarray(
        ImageCms.profileToProfile(pil, src, dst, outputMode="RGB"),
        dtype=np.float32,  # type: ignore[arg-type]
    )
    # transform the neighbouring 8-bit level and interpolate the fractional part
    up = np.clip(base.astype(np.int16) + 1, 0, 255).astype(np.uint8)
    out_up = np.asarray(
        ImageCms.profileToProfile(Image.fromarray(up, mode="RGB"), src, dst, outputMode="RGB"),  # type: ignore[arg-type]
        dtype=np.float32,
    )
    frac = np.clip(arr * 255.0 - base.astype(np.float32), 0.0, 1.0)
    res = out + (out_up - out) * frac
    return (res / 255.0).astype(np.float32)


def _to_float(im: Image.Image) -> NDArray[np.float32]:
    im = ImageOps.exif_transpose(im) or im
    if im.mode in {"I;16", "I;16B", "I;16L", "I"}:
        arr = np.asarray(im, dtype=np.float64)
        scale = 65535.0 if float(np.max(arr)) > 255 else 255.0
        gray = np.clip(arr / scale, 0.0, 1.0)
        return np.repeat(gray[..., None], 3, axis=-1).astype(np.float32)
    rgb = im.convert("RGB")
    return (np.asarray(rgb, dtype=np.float32) / 255.0).astype(np.float32)


def _read_opened(im: Image.Image) -> LoadedImage:
    bits, gray = _bits_and_layout(im)
    icc = im.info.get("icc_profile")
    try:
        orientation = im.getexif().get(0x0112)
    except Exception:
        orientation = None
    arr = _decode_pixels(im, bits)
    # read EXIF after decoding: cleaning it resets the orientation tag in place
    exif = _clean_exif(im)
    if bits > 8 and im.mode == "RGB":
        arr = _apply_orientation(arr, orientation)
    arr, out_icc, desc, converted = _to_srgb(arr, icc)
    exif = _update_exif_size(exif, arr.shape[1], arr.shape[0])
    meta = ImageMetadata(
        exif=exif,
        icc=out_icc,
        bits=16 if bits > 8 else 8,
        grayscale=gray,
        source_profile=desc,
        converted_to_srgb=converted,
    )
    return LoadedImage(np.ascontiguousarray(arr, dtype=np.float32), meta)


def read_image(path: str | os.PathLike[str]) -> LoadedImage:
    """Load pixels and metadata.

    Pixels are float32 RGB in [0, 1] and in sRGB: if the file embeds a non-sRGB ICC profile
    (Display P3, Adobe RGB, ProPhoto), they are converted to sRGB. 16-bit sources keep their
    precision. EXIF orientation is applied to the pixels.
    """
    _check_heif_support(path)
    with Image.open(path) as im:
        return _read_opened(im)


def load_image(path: str | os.PathLike[str]) -> NDArray[np.float32]:
    """Load an image as float32 RGB in [0, 1], shape ``(H, W, 3)``.

    8-bit and 16-bit images are supported, EXIF orientation is applied, alpha is dropped and
    pixels tagged with a non-sRGB ICC profile are converted to sRGB.
    """
    return read_image(path).image


def decode_image(data: bytes) -> NDArray[np.float32]:
    """Decode encoded image bytes (JPEG, PNG, TIFF, WebP, ...) like :func:`load_image`."""
    try:
        with Image.open(io.BytesIO(data)) as im:
            return _read_opened(im).image
    except (OSError, SyntaxError) as exc:
        raise ValueError(f"could not decode image: {exc}") from exc


def encode_image(image: NDArray[np.floating], fmt: str = "jpeg", quality: int = 92) -> bytes:
    """Encode a float RGB image to JPEG / PNG / WebP bytes."""
    fmt = fmt.lower()
    pil_fmt = {"jpg": "JPEG", "jpeg": "JPEG", "png": "PNG", "webp": "WEBP"}.get(fmt)
    if pil_fmt is None:
        raise ValueError(f"unsupported format {fmt!r}; use jpeg, png or webp")
    buf = io.BytesIO()
    im = Image.fromarray(to_uint8(image), mode="RGB")
    if pil_fmt == "PNG":
        im.save(buf, format=pil_fmt)
    else:
        im.save(buf, format=pil_fmt, quality=quality)
    return buf.getvalue()


def to_uint8(image: NDArray[np.floating]) -> NDArray[np.uint8]:
    """Quantize a float image in [0, 1] to 8 bits (rounded, clipped)."""
    return np.clip(np.rint(np.asarray(image) * 255.0), 0, 255).astype(np.uint8)


def _to_uint16(image: NDArray[np.floating]) -> NDArray[np.uint16]:
    return np.clip(np.rint(np.asarray(image, dtype=np.float64) * 65535.0), 0, 65535).astype(
        np.uint16
    )


def save_image(
    path: str | os.PathLike[str],
    image: NDArray[np.floating],
    quality: int = 95,
    metadata: ImageMetadata | None = None,
) -> Path:
    """Save a float RGB image in [0, 1] (JPEG/PNG/TIFF/WebP chosen by extension).

    With ``metadata`` from :func:`read_image`, the EXIF block and an ICC profile are written
    back, and a 16-bit TIFF source is written as 16-bit TIFF (grayscale stays grayscale).
    HEIC sources are written as JPEG, PNG or TIFF depending on the output extension.
    """
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    suffix = p.suffix.lower()
    icc = metadata.icc if metadata is not None and metadata.icc else None
    exif = (
        metadata.exif
        if metadata is not None
        and metadata.exif
        and suffix in {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp"}
        else None
    )
    if suffix in {".tif", ".tiff"} and metadata is not None and metadata.bits == 16:
        from .tiff16 import write_tiff16

        write_tiff16(str(p), image, metadata.grayscale, metadata.exif, metadata.icc)
        return p
    if suffix in HEIF_EXTENSIONS:
        raise ValueError(
            f"cannot write {p.name}: HEIC/HEIF output is not supported; "
            "choose a .jpg, .png or .tif output name"
        )
    im = Image.fromarray(to_uint8(image), mode="RGB")
    if suffix in {".jpg", ".jpeg", ".webp"}:
        if icc and exif:
            im.save(p, quality=quality, icc_profile=icc, exif=exif)
        elif icc:
            im.save(p, quality=quality, icc_profile=icc)
        elif exif:
            im.save(p, quality=quality, exif=exif)
        else:
            im.save(p, quality=quality)
    elif icc and exif:
        im.save(p, icc_profile=icc, exif=exif)
    elif icc:
        im.save(p, icc_profile=icc)
    elif exif:
        im.save(p, exif=exif)
    else:
        im.save(p)
    return p


def list_images(path: str | os.PathLike[str]) -> list[Path]:
    """Return ``[path]`` for an image file or the sorted images inside a directory."""
    p = Path(path)
    if p.is_dir():
        files = sorted(f for f in p.iterdir() if f.suffix.lower() in IMAGE_EXTENSIONS)
        if not files:
            raise FileNotFoundError(f"no images found in {p}")
        return files
    if not p.exists():
        raise FileNotFoundError(p)
    return [p]


def downscale(image: NDArray[np.floating], max_side: int) -> NDArray[np.float32]:
    """Downscale so the longest side is at most ``max_side`` (high-quality Lanczos)."""
    h, w = image.shape[:2]
    if max(h, w) <= max_side:
        return np.asarray(image, dtype=np.float32)
    s = max_side / max(h, w)
    im = Image.fromarray(to_uint8(image), mode="RGB")
    im = im.resize((max(1, round(w * s)), max(1, round(h * s))), Image.Resampling.LANCZOS)
    return (np.asarray(im, dtype=np.float32) / 255.0).astype(np.float32)
