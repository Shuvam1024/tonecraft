"""Minimal little-endian TIFF writer for 16-bit output, keeping EXIF tags and the ICC profile."""

from __future__ import annotations

import struct

import numpy as np
from numpy.typing import NDArray

# Tags that describe the pixel layout or point at file offsets; they are written fresh.
_STRUCTURAL = frozenset(
    {
        256, 257, 258, 259, 262, 273, 277, 278, 279, 284, 317, 320, 322, 323, 324, 325,
        330, 338, 339, 34665, 34853, 40965, 513, 514, 34675,
    }
)  # fmt: skip

_TYPE_SIZE = {1: 1, 2: 1, 3: 2, 4: 4, 5: 8, 6: 1, 7: 1, 8: 2, 9: 4, 10: 8, 11: 4, 12: 8}


def _read_ifd(buf: bytes, offset: int, bo: str) -> tuple[list[tuple[int, int, int, bytes]], int]:
    """Return [(tag, type, count, raw value bytes)] and the next-IFD offset."""
    (n,) = struct.unpack_from(bo + "H", buf, offset)
    entries = []
    for i in range(n):
        pos = offset + 2 + 12 * i
        tag, typ, count = struct.unpack_from(bo + "HHI", buf, pos)
        size = _TYPE_SIZE.get(typ, 1) * count
        if size <= 4:
            raw = buf[pos + 8 : pos + 8 + size]
        else:
            (ptr,) = struct.unpack_from(bo + "I", buf, pos + 8)
            raw = buf[ptr : ptr + size]
        entries.append((tag, typ, count, raw))
    (nxt,) = struct.unpack_from(bo + "I", buf, offset + 2 + 12 * n)
    return entries, nxt


def _swap(typ: int, raw: bytes) -> bytes:
    size = _TYPE_SIZE.get(typ, 1)
    if size == 1 or typ == 2 or typ == 7:
        return raw
    unit = 4 if typ in (5, 10) else size
    out = bytearray()
    for i in range(0, len(raw) - unit + 1, unit):
        chunk = raw[i : i + unit]
        if typ in (5, 10):
            out += chunk[:4][::-1] + chunk[4:][::-1]
        else:
            out += chunk[::-1]
    return bytes(out)


def _exif_entries(
    exif: bytes | None,
) -> tuple[list[tuple[int, int, int, bytes]], list[tuple[int, int, int, bytes]]]:
    """Top-level and Exif-IFD entries from an EXIF block, converted to little endian."""
    if not exif:
        return [], []
    buf = exif[6:] if exif[:6] == b"Exif\x00\x00" else exif
    if buf[:2] == b"II":
        bo = "<"
    elif buf[:2] == b"MM":
        bo = ">"
    else:
        return [], []
    try:
        (first,) = struct.unpack_from(bo + "I", buf, 4)
        top, _ = _read_ifd(buf, first, bo)
        exif_entries: list[tuple[int, int, int, bytes]] = []
        for tag, _typ, _count, raw in top:
            if tag == 34665:
                (ptr,) = struct.unpack(bo + "I", raw[:4])
                exif_entries, _ = _read_ifd(buf, ptr, bo)
        if bo == ">":
            top = [(t, y, c, _swap(y, r)) for t, y, c, r in top]
            exif_entries = [(t, y, c, _swap(y, r)) for t, y, c, r in exif_entries]
    except (struct.error, IndexError):
        return [], []
    top = [e for e in top if e[0] not in _STRUCTURAL]
    exif_entries = [e for e in exif_entries if e[0] not in _STRUCTURAL]
    return top, exif_entries


def write_tiff16(
    path: str,
    image: NDArray[np.floating],
    grayscale: bool,
    exif: bytes | None,
    icc: bytes | None,
) -> None:
    """Write ``image`` (float in [0, 1]) as an uncompressed 16-bit TIFF."""
    arr = np.clip(np.rint(np.asarray(image, dtype=np.float64) * 65535.0), 0, 65535).astype("<u2")
    if grayscale:
        arr = arr[..., 0] if arr.ndim == 3 else arr
        samples = 1
        photometric = 1
    else:
        samples = 3
        photometric = 2
    h, w = arr.shape[:2]
    pixels = arr.tobytes()

    top, exif_ifd = _exif_entries(exif)
    entries: list[tuple[int, int, int, bytes]] = [
        (256, 4, 1, struct.pack("<I", w)),
        (257, 4, 1, struct.pack("<I", h)),
        (258, 3, samples, struct.pack("<" + "H" * samples, *([16] * samples))),
        (259, 3, 1, struct.pack("<H", 1)),
        (262, 3, 1, struct.pack("<H", photometric)),
        (273, 4, 1, b"\x00\x00\x00\x00"),  # filled in later
        (277, 3, 1, struct.pack("<H", samples)),
        (278, 4, 1, struct.pack("<I", h)),
        (279, 4, 1, struct.pack("<I", len(pixels))),
        (284, 3, 1, struct.pack("<H", 1)),
    ]
    entries += top
    if icc:
        entries.append((34675, 7, len(icc), icc))
    if exif_ifd:
        entries.append((34665, 4, 1, b"\x00\x00\x00\x00"))
    # later entries with the same tag win only if unique; drop duplicates from EXIF
    seen: dict[int, tuple[int, int, int, bytes]] = {}
    for e in entries:
        seen.setdefault(e[0], e)
    entries = sorted(seen.values(), key=lambda e: e[0])

    ifd_offset = 8
    ifd_size = 2 + 12 * len(entries) + 4
    data = bytearray()
    data_start = ifd_offset + ifd_size

    def place(raw: bytes) -> int:
        nonlocal data
        if len(data) % 2:
            data += b"\x00"
        off = data_start + len(data)
        data += raw
        return off

    exif_blob_offset = 0
    if exif_ifd:
        exif_ifd = sorted(exif_ifd, key=lambda e: e[0])
        sub = bytearray(struct.pack("<H", len(exif_ifd)))
        sub_entries_bytes = bytearray()
        # compute offsets after we know where the sub-IFD starts; reserve later
        sub_ifd_len = 2 + 12 * len(exif_ifd) + 4
        # place sub IFD first in data area
        if len(data) % 2:
            data += b"\x00"
        sub_off = data_start + len(data)
        data += b"\x00" * sub_ifd_len
        for tag, typ, count, raw in exif_ifd:
            size = len(raw)
            val = raw + b"\x00" * (4 - size) if size <= 4 else struct.pack("<I", place(raw))
            sub_entries_bytes += struct.pack("<HHI", tag, typ, count) + val
        sub = bytearray(struct.pack("<H", len(exif_ifd)) + sub_entries_bytes + struct.pack("<I", 0))
        data[sub_off - data_start : sub_off - data_start + len(sub)] = bytearray(sub)
        exif_blob_offset = sub_off

    pixel_offset = place(pixels)
    ifd = bytearray(struct.pack("<H", len(entries)))
    for tag, typ, count, raw in entries:
        if tag == 273:
            raw = struct.pack("<I", pixel_offset)
        elif tag == 34665:
            raw = struct.pack("<I", exif_blob_offset)
        size = len(raw)
        val = raw + b"\x00" * (4 - size) if size <= 4 else struct.pack("<I", place(raw))
        ifd += struct.pack("<HHI", tag, typ, count) + val
    ifd += struct.pack("<I", 0)
    out = b"II" + struct.pack("<HI", 42, ifd_offset) + bytes(ifd) + bytes(data)
    with open(path, "wb") as fh:
        fh.write(out)
