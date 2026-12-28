"""3D LUT engine: the ``Lut3D`` model, Adobe/Iridas ``.cube`` I/O, interpolation and algebra.

Tables are stored as ``(N, N, N, 3)`` arrays indexed ``table[r, g, b]``. The ``.cube``
format stores rows with red changing fastest, then green, then blue.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

FloatArray = NDArray[np.float64]
Interp = Literal["tetrahedral", "trilinear"]

STANDARD_SIZES: tuple[int, ...] = (17, 33, 65)
MIN_SIZE = 2
MAX_SIZE = 256


class CubeFormatError(ValueError):
    """Raised when a ``.cube`` file is malformed."""


@dataclass
class Lut3D:
    """A 3D colour lookup table.

    Attributes:
        table: ``(N, N, N, 3)`` float64 output colours indexed ``[r, g, b]``.
        title: optional human-readable title written as ``TITLE``.
        domain_min: lower input bound per channel.
        domain_max: upper input bound per channel.
    """

    table: FloatArray
    title: str = ""
    domain_min: FloatArray = field(default_factory=lambda: np.zeros(3))
    domain_max: FloatArray = field(default_factory=lambda: np.ones(3))

    def __post_init__(self) -> None:
        self.table = np.asarray(self.table, dtype=np.float64)
        t = self.table
        if t.ndim != 4 or t.shape[3] != 3 or not (t.shape[0] == t.shape[1] == t.shape[2]):
            raise ValueError(f"LUT table must have shape (N, N, N, 3), got {t.shape}")
        if not MIN_SIZE <= t.shape[0] <= MAX_SIZE:
            raise ValueError(f"LUT size must be in [{MIN_SIZE}, {MAX_SIZE}], got {t.shape[0]}")
        if not np.all(np.isfinite(t)):
            raise ValueError("LUT table contains non-finite values")
        self.domain_min = np.asarray(self.domain_min, dtype=np.float64).reshape(3)
        self.domain_max = np.asarray(self.domain_max, dtype=np.float64).reshape(3)
        if np.any(self.domain_min >= self.domain_max):
            raise ValueError("DOMAIN_MIN must be strictly less than DOMAIN_MAX")

    @property
    def size(self) -> int:
        """Lattice size N."""
        return int(self.table.shape[0])

    def copy(self) -> Lut3D:
        return Lut3D(self.table.copy(), self.title, self.domain_min.copy(), self.domain_max.copy())

    def __call__(self, rgb: ArrayLike, interp: Interp = "tetrahedral") -> FloatArray:
        return apply(self, rgb, interp=interp)


# --------------------------------------------------------------------------------------
# Construction
# --------------------------------------------------------------------------------------


def lattice_coords(size: int) -> FloatArray:
    """Input coordinates of every lattice node, shape ``(N, N, N, 3)``, in [0, 1]."""
    axis = np.linspace(0.0, 1.0, size)
    r, g, b = np.meshgrid(axis, axis, axis, indexing="ij")
    return np.stack([r, g, b], axis=-1)


def identity(size: int = 33, title: str = "identity") -> Lut3D:
    """The identity LUT of the given lattice size."""
    return Lut3D(lattice_coords(size), title=title)


def from_function(fn: object, size: int = 33, title: str = "") -> Lut3D:
    """Bake a vectorized colour function ``fn(rgb (..., 3)) -> (..., 3)`` into a LUT."""
    if not callable(fn):
        raise TypeError("fn must be callable")
    coords = lattice_coords(size).reshape(-1, 3)
    out = np.asarray(fn(coords), dtype=np.float64).reshape(size, size, size, 3)
    return Lut3D(out, title=title)


# --------------------------------------------------------------------------------------
# .cube I/O
# --------------------------------------------------------------------------------------


def _floats(tokens: list[str], lineno: int, what: str) -> list[float]:
    if len(tokens) != 3:
        raise CubeFormatError(f"line {lineno}: {what} needs 3 values, got {len(tokens)}")
    try:
        vals = [float(t) for t in tokens]
    except ValueError as exc:
        raise CubeFormatError(f"line {lineno}: non-numeric value in {what}") from exc
    if not all(np.isfinite(vals)):
        raise CubeFormatError(f"line {lineno}: non-finite value in {what}")
    return vals


def parse_cube(text: str) -> Lut3D:
    """Parse the contents of an Adobe/Iridas ``.cube`` 3D LUT file."""
    title = ""
    size: int | None = None
    dmin: list[float] | None = None
    dmax: list[float] | None = None
    rows: list[list[float]] = []
    seen: set[str] = set()

    for lineno, raw in enumerate(text.splitlines(), start=1):
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        head = line.split(None, 1)[0]
        upper = head.upper()
        if upper in {"TITLE", "LUT_3D_SIZE", "DOMAIN_MIN", "DOMAIN_MAX", "LUT_1D_SIZE"}:
            if rows:
                raise CubeFormatError(f"line {lineno}: keyword {upper} after table data")
            if upper in seen:
                raise CubeFormatError(f"line {lineno}: duplicate keyword {upper}")
            seen.add(upper)
        if upper == "TITLE":
            rest = line[len(head) :].strip()
            if len(rest) >= 2 and rest[0] == rest[-1] == '"':
                rest = rest[1:-1]
            title = rest
        elif upper == "LUT_1D_SIZE":
            raise CubeFormatError(f"line {lineno}: 1D LUTs are not supported")
        elif upper == "LUT_3D_SIZE":
            parts = line.split()
            if len(parts) != 2:
                raise CubeFormatError(f"line {lineno}: LUT_3D_SIZE needs one integer")
            try:
                size = int(parts[1])
            except ValueError as exc:
                raise CubeFormatError(f"line {lineno}: LUT_3D_SIZE is not an integer") from exc
            if not MIN_SIZE <= size <= MAX_SIZE:
                raise CubeFormatError(
                    f"line {lineno}: LUT_3D_SIZE must be in [{MIN_SIZE}, {MAX_SIZE}]"
                )
        elif upper == "DOMAIN_MIN":
            dmin = _floats(line.split()[1:], lineno, "DOMAIN_MIN")
        elif upper == "DOMAIN_MAX":
            dmax = _floats(line.split()[1:], lineno, "DOMAIN_MAX")
        elif head[0].isalpha() and head.replace("_", "").isalnum() and not _is_number(head):
            # Unknown keywords (e.g. LUT_IN_VIDEO_RANGE) are ignored as the spec allows.
            continue
        else:
            rows.append(_floats(line.split(), lineno, "table row"))

    if size is None:
        raise CubeFormatError("missing LUT_3D_SIZE")
    expected = size**3
    if len(rows) != expected:
        raise CubeFormatError(f"expected {expected} table rows for size {size}, got {len(rows)}")
    data = np.asarray(rows, dtype=np.float64).reshape(size, size, size, 3)  # [b, g, r]
    table = data.transpose(2, 1, 0, 3).copy()
    try:
        return Lut3D(
            table,
            title=title,
            domain_min=np.zeros(3) if dmin is None else np.array(dmin),
            domain_max=np.ones(3) if dmax is None else np.array(dmax),
        )
    except ValueError as exc:
        raise CubeFormatError(str(exc)) from exc


def _is_number(token: str) -> bool:
    try:
        float(token)
    except ValueError:
        return False
    return True


def format_cube(lut: Lut3D, comments: tuple[str, ...] = (), decimals: int = 6) -> str:
    """Serialize a LUT to ``.cube`` text."""
    lines = [f"# {c}" for c in comments]
    lines.append("# Created with lutforge")
    if lut.title:
        safe = lut.title.replace('"', "'")
        lines.append(f'TITLE "{safe}"')
    lines.append(f"LUT_3D_SIZE {lut.size}")
    lines.append("DOMAIN_MIN " + " ".join(f"{v:.{decimals}f}" for v in lut.domain_min))
    lines.append("DOMAIN_MAX " + " ".join(f"{v:.{decimals}f}" for v in lut.domain_max))
    data = lut.table.transpose(2, 1, 0, 3).reshape(-1, 3)
    fmt = f"{{:.{decimals}f}} {{:.{decimals}f}} {{:.{decimals}f}}"
    lines.extend(fmt.format(*row) for row in data)
    return "\n".join(lines) + "\n"


def read_cube(path: str | os.PathLike[str]) -> Lut3D:
    """Read a ``.cube`` file from disk."""
    return parse_cube(Path(path).read_text(encoding="utf-8", errors="replace"))


def write_cube(lut: Lut3D, path: str | os.PathLike[str], comments: tuple[str, ...] = ()) -> Path:
    """Write a LUT to a ``.cube`` file and return its path."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(format_cube(lut, comments), encoding="utf-8")
    return p


# --------------------------------------------------------------------------------------
# Interpolation
# --------------------------------------------------------------------------------------


def _prepare(
    lut: Lut3D, rgb: ArrayLike
) -> tuple[FloatArray, NDArray[np.intp], FloatArray, tuple[int, ...]]:
    x = np.asarray(rgb, dtype=np.float64)
    if x.shape[-1:] != (3,):
        raise ValueError(f"expected trailing dimension 3, got {x.shape}")
    shape = x.shape
    flat = x.reshape(-1, 3)
    n = lut.size
    u = (flat - lut.domain_min) / (lut.domain_max - lut.domain_min) * (n - 1)
    u = np.clip(u, 0.0, n - 1)
    base = np.minimum(np.floor(u).astype(np.intp), n - 2)
    frac = u - base
    return lut.table, base, frac, shape


def _corner(table: FloatArray, base: NDArray[np.intp], dr: int, dg: int, db: int) -> FloatArray:
    return table[base[:, 0] + dr, base[:, 1] + dg, base[:, 2] + db]


def apply_trilinear(lut: Lut3D, rgb: ArrayLike) -> FloatArray:
    """Apply a LUT with trilinear interpolation (8 corners per cell)."""
    table, base, f, shape = _prepare(lut, rgb)
    fr, fg, fb = f[:, 0:1], f[:, 1:2], f[:, 2:3]
    c00 = _corner(table, base, 0, 0, 0) * (1 - fr) + _corner(table, base, 1, 0, 0) * fr
    c01 = _corner(table, base, 0, 0, 1) * (1 - fr) + _corner(table, base, 1, 0, 1) * fr
    c10 = _corner(table, base, 0, 1, 0) * (1 - fr) + _corner(table, base, 1, 1, 0) * fr
    c11 = _corner(table, base, 0, 1, 1) * (1 - fr) + _corner(table, base, 1, 1, 1) * fr
    c0 = c00 * (1 - fg) + c10 * fg
    c1 = c01 * (1 - fg) + c11 * fg
    out = c0 * (1 - fb) + c1 * fb
    return out.reshape(shape)


def apply_tetrahedral(lut: Lut3D, rgb: ArrayLike) -> FloatArray:
    """Apply a LUT with tetrahedral interpolation (4 vertices of one of 6 tetrahedra).

    All six tetrahedra share the cell's main diagonal, so neutral inputs are interpolated
    purely from neutral-axis nodes.
    """
    table, base, f, shape = _prepare(lut, rgb)
    fr, fg, fb = f[:, 0:1], f[:, 1:2], f[:, 2:3]
    c000 = _corner(table, base, 0, 0, 0)
    c111 = _corner(table, base, 1, 1, 1)
    c100 = _corner(table, base, 1, 0, 0)
    c010 = _corner(table, base, 0, 1, 0)
    c001 = _corner(table, base, 0, 0, 1)
    c110 = _corner(table, base, 1, 1, 0)
    c101 = _corner(table, base, 1, 0, 1)
    c011 = _corner(table, base, 0, 1, 1)

    out = np.empty_like(c000)
    r_ge_g = fr >= fg
    g_ge_b = fg >= fb
    r_ge_b = fr >= fb

    cases = [
        # (mask, first vertex, second vertex, weights (w1, w2, w3))
        (r_ge_g & g_ge_b, c100, c110, (fr, fg, fb)),
        (r_ge_g & ~g_ge_b & r_ge_b, c100, c101, (fr, fb, fg)),
        (r_ge_g & ~g_ge_b & ~r_ge_b, c001, c101, (fb, fr, fg)),
        (~r_ge_g & ~g_ge_b, c001, c011, (fb, fg, fr)),
        (~r_ge_g & g_ge_b & ~r_ge_b, c010, c011, (fg, fb, fr)),
        (~r_ge_g & g_ge_b & r_ge_b, c010, c110, (fg, fr, fb)),
    ]
    for mask, v1, v2, (w1, w2, w3) in cases:
        m = mask[:, 0]
        if not np.any(m):
            continue
        out[m] = (
            c000[m]
            + w1[m] * (v1[m] - c000[m])
            + w2[m] * (v2[m] - v1[m])
            + w3[m] * (c111[m] - v2[m])
        )
    return out.reshape(shape)


def apply(lut: Lut3D, rgb: ArrayLike, interp: Interp = "tetrahedral") -> FloatArray:
    """Apply a LUT to colours of shape ``(..., 3)`` (e.g. an ``(H, W, 3)`` image)."""
    if interp == "tetrahedral":
        return apply_tetrahedral(lut, rgb)
    if interp == "trilinear":
        return apply_trilinear(lut, rgb)
    raise ValueError(f"unknown interpolation {interp!r}; use 'tetrahedral' or 'trilinear'")


def apply_image(
    lut: Lut3D,
    image: ArrayLike,
    strength: float = 1.0,
    interp: Interp = "tetrahedral",
    chunk: int = 1 << 20,
) -> FloatArray:
    """Grade an image in chunks (bounded memory) with an optional strength mix, clipped."""
    img = np.asarray(image, dtype=np.float64)
    flat = img.reshape(-1, 3)
    out = np.empty_like(flat)
    for start in range(0, flat.shape[0], chunk):
        sl = slice(start, start + chunk)
        out[sl] = apply(lut, flat[sl], interp=interp)
    if strength != 1.0:
        out = flat + strength * (out - flat)
    return np.clip(out, 0.0, 1.0).reshape(img.shape)


# --------------------------------------------------------------------------------------
# LUT algebra
# --------------------------------------------------------------------------------------


def normalize_domain(lut: Lut3D) -> Lut3D:
    """Rebake a LUT with a non-unit domain onto the standard [0, 1] domain."""
    if np.allclose(lut.domain_min, 0.0) and np.allclose(lut.domain_max, 1.0):
        return lut.copy()
    coords = lattice_coords(lut.size)
    out = apply_tetrahedral(lut, coords)
    return Lut3D(out, title=lut.title)


def resample(lut: Lut3D, size: int, interp: Interp = "tetrahedral") -> Lut3D:
    """Resample a LUT to a different lattice size (domain normalized to [0, 1])."""
    lut = normalize_domain(lut)
    if size == lut.size:
        return lut
    out = apply(lut, lattice_coords(size), interp=interp)
    return Lut3D(out, title=lut.title)


def mix(lut: Lut3D, strength: float) -> Lut3D:
    """Opacity mix with identity: ``(1 - s) * I + s * L``. Exact for both interpolators."""
    if not 0.0 <= strength <= 2.0:
        raise ValueError("strength must be in [0, 2]")
    lut = normalize_domain(lut)
    ident = lattice_coords(lut.size)
    return Lut3D(ident + strength * (lut.table - ident), title=lut.title)


def blend(a: Lut3D, b: Lut3D, weight: float = 0.5, title: str = "") -> Lut3D:
    """Linear blend ``(1 - w) * a + w * b``; ``b`` is resampled to ``a``'s size."""
    if not 0.0 <= weight <= 1.0:
        raise ValueError("weight must be in [0, 1]")
    a = normalize_domain(a)
    b = resample(b, a.size)
    t = (1.0 - weight) * a.table + weight * b.table
    return Lut3D(t, title=title or f"{a.title or 'a'} x {b.title or 'b'} ({weight:.2f})")


def compose(first: Lut3D, second: Lut3D, size: int | None = None, title: str = "") -> Lut3D:
    """Chain two LUTs: the result maps ``x -> second(first(x))``."""
    first = normalize_domain(first)
    n = size or max(first.size, second.size)
    coords = lattice_coords(n)
    mid = apply_tetrahedral(first, coords)
    out = apply_tetrahedral(second, np.clip(mid, 0.0, 1.0))
    return Lut3D(out, title=title or f"{first.title or 'a'} > {second.title or 'b'}")


def clip(lut: Lut3D) -> Lut3D:
    """Clip LUT outputs to [0, 1]."""
    return Lut3D(np.clip(lut.table, 0.0, 1.0), lut.title, lut.domain_min, lut.domain_max)
