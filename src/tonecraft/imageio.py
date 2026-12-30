"""Image loading and saving (float32 RGB in [0, 1])."""

from __future__ import annotations

import io
import os
from pathlib import Path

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


def _to_float(im: Image.Image) -> NDArray[np.float32]:
    im = ImageOps.exif_transpose(im) or im
    if im.mode in {"I;16", "I;16B", "I;16L", "I"}:
        arr = np.asarray(im, dtype=np.float64)
        scale = 65535.0 if float(np.max(arr)) > 255 else 255.0
        gray = np.clip(arr / scale, 0.0, 1.0)
        return np.repeat(gray[..., None], 3, axis=-1).astype(np.float32)
    rgb = im.convert("RGB")
    return (np.asarray(rgb, dtype=np.float32) / 255.0).astype(np.float32)


def load_image(path: str | os.PathLike[str]) -> NDArray[np.float32]:
    """Load an image as float32 RGB in [0, 1], shape ``(H, W, 3)``.

    8-bit and 16-bit grayscale images are supported, EXIF orientation is applied and alpha
    is dropped.
    """
    _check_heif_support(path)
    with Image.open(path) as im:
        return _to_float(im)


def decode_image(data: bytes) -> NDArray[np.float32]:
    """Decode encoded image bytes (JPEG, PNG, TIFF, WebP, ...) like :func:`load_image`."""
    try:
        with Image.open(io.BytesIO(data)) as im:
            return _to_float(im)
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


def save_image(
    path: str | os.PathLike[str], image: NDArray[np.floating], quality: int = 95
) -> Path:
    """Save a float RGB image in [0, 1] (JPEG/PNG/TIFF/WebP chosen by extension)."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    im = Image.fromarray(to_uint8(image), mode="RGB")
    if p.suffix.lower() in {".jpg", ".jpeg", ".webp"}:
        im.save(p, quality=quality)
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
