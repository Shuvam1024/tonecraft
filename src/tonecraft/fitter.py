"""Regularized 3D LUT fitting from scattered colour pairs.

Given sample colours ``x_i -> y_i`` (sRGB in [0, 1]), find a lattice LUT that reproduces
them while staying smooth. Three solvers share one objective:

* ``lattice`` (default): sparse least squares on the lattice offsets with a 3D graph
  Laplacian (thin-plate / biharmonic) smoothness penalty, solved exactly with SciPy.
* ``rbf``: ridge-regularized thin-plate-spline RBF on voxel-averaged centres.
* ``neural``: the lattice as a PyTorch tensor optimized with Adam (CPU or CUDA).

Every solver finishes with a neutral-axis monotonic projection, so gray ramps can never
invert, and clips outputs to [0, 1].
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from scipy import sparse
from scipy.sparse import linalg as splinalg

from .color import oklab_to_srgb, srgb_to_oklab
from .cube import Lut3D, apply_tetrahedral, lattice_coords

FloatArray = NDArray[np.float64]
Method = Literal["lattice", "rbf", "neural"]

#: Default control-lattice size for the lattice and neural solvers. The solve is exact on
#: this lattice and the result is upsampled with cubic B-splines to the requested size.
CONTROL_SIZE = 17
#: Scale that maps the user-facing smoothness (default 0.15) to the penalty weight.
SMOOTHNESS_SCALE = 2e-4
#: Tiny ridge towards identity (keeps the system SPD, calms unconstrained regions).
RIDGE = 1e-7
#: Minimum gray-axis OKLab lightness slope (continuous units) after projection; the
#: per-node step is MONOTONIC_EPS / (N - 1). Keeps ramps from flattening into posterization.
MONOTONIC_EPS = 0.08


@dataclass(frozen=True)
class FitResult:
    """A fitted LUT plus fit diagnostics."""

    lut: Lut3D
    method: str
    rmse: float
    seconds: float
    gray_corrections: int


def trilinear_weights(x: FloatArray, size: int) -> sparse.csr_matrix:
    """Sparse (n, N^3) matrix W with ``W @ table.reshape(-1, 3) == trilinear(x)``."""
    x = np.clip(np.asarray(x, dtype=np.float64).reshape(-1, 3), 0.0, 1.0)
    n = x.shape[0]
    u = x * (size - 1)
    base = np.minimum(np.floor(u).astype(np.int64), size - 2)
    f = u - base
    rows, cols, vals = [], [], []
    idx = np.arange(n)
    for dr in (0, 1):
        wr = f[:, 0] if dr else 1.0 - f[:, 0]
        for dg in (0, 1):
            wg = f[:, 1] if dg else 1.0 - f[:, 1]
            for db in (0, 1):
                wb = f[:, 2] if db else 1.0 - f[:, 2]
                node = ((base[:, 0] + dr) * size + (base[:, 1] + dg)) * size + (base[:, 2] + db)
                rows.append(idx)
                cols.append(node)
                vals.append(wr * wg * wb)
    return sparse.csr_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(n, size**3),
    )


def laplacian_3d(size: int) -> sparse.csr_matrix:
    """7-point graph Laplacian of an N^3 lattice (Neumann boundary), C-order [r, g, b]."""
    d1 = sparse.diags([-np.ones(size - 1), np.ones(size - 1)], [0, 1], shape=(size - 1, size))
    eye = sparse.identity(size, format="csr")
    dr = sparse.kron(sparse.kron(d1, eye), eye)
    dg = sparse.kron(sparse.kron(eye, d1), eye)
    db = sparse.kron(sparse.kron(eye, eye), d1)
    lap = dr.T @ dr + dg.T @ dg + db.T @ db
    return sparse.csr_matrix(lap)


def curvature_energy(table: FloatArray) -> float:
    """Mean squared graph-Laplacian of the LUT offsets, in continuous units."""
    n = table.shape[0]
    d = (table - lattice_coords(n)).reshape(-1, 3)
    lap = laplacian_3d(n) @ d
    return float(np.mean(lap**2) * (n - 1) ** 4)


def isotonic_increasing(y: FloatArray) -> FloatArray:
    """Pool-adjacent-violators: closest non-decreasing sequence in least squares."""
    vals: list[float] = []
    counts: list[int] = []
    for v in np.asarray(y, dtype=np.float64):
        vals.append(float(v))
        counts.append(1)
        while len(vals) > 1 and vals[-2] > vals[-1]:
            c = counts[-2] + counts[-1]
            vals[-2] = (vals[-2] * counts[-2] + vals[-1] * counts[-1]) / c
            counts[-2] = c
            vals.pop()
            counts.pop()
    return np.repeat(np.asarray(vals), counts)


def gray_axis_lightness(table: FloatArray) -> FloatArray:
    """OKLab lightness of the LUT's outputs along the neutral diagonal."""
    n = table.shape[0]
    diag = table[np.arange(n), np.arange(n), np.arange(n)]
    return np.asarray(srgb_to_oklab(np.clip(diag, 0.0, 1.0))[:, 0], dtype=np.float64)


def enforce_neutral_monotonic(
    table: FloatArray, eps: float = MONOTONIC_EPS
) -> tuple[FloatArray, int]:
    """Make OKLab lightness strictly increase along the gray axis.

    The isotonic correction on the diagonal is spread smoothly to the whole lattice as a
    function of each node's input lightness (mean of its r, g, b indices). Returns the new
    table and the number of diagonal nodes that needed correction.
    """
    n = table.shape[0]
    out = np.clip(table, 0.0, 1.0)
    fixed_total = 0
    for _ in range(4):
        lum = gray_axis_lightness(out)
        ramp = np.arange(n) * eps / (n - 1)
        target = isotonic_increasing(lum - ramp) + ramp
        corr = target - lum
        bad = int(np.sum(np.abs(corr) > 1e-9))
        if bad == 0:
            break
        fixed_total = max(fixed_total, bad)
        idx = np.indices((n, n, n)).mean(axis=0)
        c_field = np.interp(idx, np.arange(n), corr)
        lab = srgb_to_oklab(out)
        lab[..., 0] += c_field
        out = np.clip(oklab_to_srgb(lab), 0.0, 1.0)
    return out, fixed_total


def _smoothness_weight(smoothness: float, size: int) -> float:
    return SMOOTHNESS_SCALE * smoothness * (size - 1) ** 4 / size**3


def _normal_equations(
    x: FloatArray,
    y: FloatArray,
    size: int,
    smoothness: float,
    sample_weight: FloatArray | None = None,
) -> tuple[sparse.csr_matrix, FloatArray]:
    n = x.shape[0]
    s = np.ones(n) if sample_weight is None else sample_weight / np.mean(sample_weight)
    w = trilinear_weights(x, size)
    ws = sparse.diags(s) @ w
    lap = laplacian_3d(size)
    lam = _smoothness_weight(smoothness, size)
    a = (w.T @ ws) / n + lam * (lap.T @ lap) + RIDGE * sparse.identity(size**3)
    rhs = np.asarray(ws.T @ (y - x)) / n
    return sparse.csr_matrix(a), rhs


def _fit_lattice(
    x: FloatArray,
    y: FloatArray,
    size: int,
    smoothness: float,
    sample_weight: FloatArray | None = None,
) -> FloatArray:
    """Solve the regularized normal equations exactly (sparse LU, one factorization)."""
    a, rhs = _normal_equations(x, y, size, smoothness, sample_weight)
    solve = splinalg.factorized(sparse.csc_matrix(a))
    d = np.stack([solve(rhs[:, c]) for c in range(3)], axis=-1)
    return np.asarray(lattice_coords(size) + d.reshape(size, size, size, 3), dtype=np.float64)


def upsample_cubic(table: FloatArray, size: int) -> FloatArray:
    """Upsample a LUT's offset field to ``size`` with interpolating cubic B-splines.

    The offset (LUT minus identity) is smooth by construction, so a C2 spline through the
    control nodes gives a fine lattice without the kinks of piecewise-linear resampling.
    """
    from scipy import ndimage

    n = table.shape[0]
    if n == size:
        return np.asarray(table, dtype=np.float64)
    # Split the offset into an affine part (reproduced exactly) and a smooth remainder that
    # the spline interpolates, so boundary handling never distorts global colour shifts.
    nodes = lattice_coords(n).reshape(-1, 3)
    design = np.concatenate([nodes, np.ones((nodes.shape[0], 1))], axis=1)
    offset = (table - lattice_coords(n)).reshape(-1, 3)
    coef, *_ = np.linalg.lstsq(design, offset, rcond=None)
    remainder = (offset - design @ coef).reshape(n, n, n, 3)
    fine_nodes = lattice_coords(size)
    fine = fine_nodes * (n - 1)
    coords = [fine[..., i] for i in range(3)]
    channels = [
        ndimage.map_coordinates(remainder[..., c], coords, order=3, mode="nearest")
        for c in range(3)
    ]
    affine = np.concatenate([fine_nodes, np.ones((*fine_nodes.shape[:3], 1))], axis=-1) @ coef
    return np.asarray(fine_nodes + affine + np.stack(channels, axis=-1), dtype=np.float64)


def _voxel_centres(
    x: FloatArray, r: FloatArray, bins: int = 14
) -> tuple[FloatArray, FloatArray, FloatArray]:
    keys = np.minimum((x * bins).astype(np.int64), bins - 1)
    flat = (keys[:, 0] * bins + keys[:, 1]) * bins + keys[:, 2]
    uniq, inv, counts = np.unique(flat, return_inverse=True, return_counts=True)
    cx = np.zeros((uniq.size, 3))
    cr = np.zeros((uniq.size, 3))
    np.add.at(cx, inv, x)
    np.add.at(cr, inv, r)
    return cx / counts[:, None], cr / counts[:, None], counts.astype(np.float64)


def _fit_rbf(x: FloatArray, y: FloatArray, size: int, smoothness: float) -> FloatArray:
    from scipy.interpolate import RBFInterpolator

    cx, cr, counts = _voxel_centres(x, y - x)
    # Identity anchors in empty regions keep extrapolation tame.
    grid = lattice_coords(5).reshape(-1, 3)
    dist = np.min(np.linalg.norm(grid[:, None, :] - cx[None, :, :], axis=-1), axis=1)
    anchors = grid[dist > 0.22]
    centres = np.concatenate([cx, anchors])
    values = np.concatenate([cr, np.zeros_like(anchors)])
    base = 1e-3 + 0.05 * smoothness
    smooth = np.concatenate([base / np.sqrt(counts), np.full(anchors.shape[0], 10 * base)])
    rbf = RBFInterpolator(centres, values, kernel="thin_plate_spline", smoothing=smooth, degree=1)
    coords = lattice_coords(size).reshape(-1, 3)
    d = rbf(coords)
    return np.asarray((coords + d).reshape(size, size, size, 3), dtype=np.float64)


def _fit_neural(
    x: FloatArray,
    y: FloatArray,
    size: int,
    smoothness: float,
    steps: int = 400,
    seed: int = 0,
    sample_weight: FloatArray | None = None,
) -> FloatArray:
    try:
        import torch
    except ImportError as exc:  # pragma: no cover - exercised only without torch
        raise ImportError("method='neural' needs PyTorch: pip install 'tonecraft[neural]'") from exc

    torch.manual_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    xt = torch.as_tensor(np.clip(x, 0, 1), dtype=torch.float32, device=device)
    rt = torch.as_tensor(y - x, dtype=torch.float32, device=device)
    sw_np = np.ones(x.shape[0]) if sample_weight is None else sample_weight / np.mean(sample_weight)
    sw = torch.as_tensor(sw_np, dtype=torch.float32, device=device)
    delta = torch.zeros((size, size, size, 3), dtype=torch.float32, device=device)
    delta.requires_grad_(True)
    opt = torch.optim.Adam([delta], lr=0.02)
    lam = _smoothness_weight(smoothness, size) * size**3 / max(1, size**3)

    u = xt * (size - 1)
    base = torch.clamp(torch.floor(u).long(), max=size - 2)
    f = u - base

    def interp(d: torch.Tensor) -> torch.Tensor:
        out = torch.zeros_like(xt)
        for dr in (0, 1):
            wr = f[:, 0] if dr else 1 - f[:, 0]
            for dg in (0, 1):
                wg = f[:, 1] if dg else 1 - f[:, 1]
                for db in (0, 1):
                    wb = f[:, 2] if db else 1 - f[:, 2]
                    v = d[base[:, 0] + dr, base[:, 1] + dg, base[:, 2] + db]
                    out = out + (wr * wg * wb)[:, None] * v
        return out

    def laplacian(d: torch.Tensor) -> torch.Tensor:
        lap = torch.zeros_like(d)
        for axis in range(3):
            diff = torch.diff(d, dim=axis)
            pad_shape = list(d.shape)
            pad_shape[axis] = 1
            zero = torch.zeros(pad_shape, dtype=d.dtype, device=d.device)
            fwd = torch.cat([diff, zero], dim=axis)
            bwd = torch.cat([zero, diff], dim=axis)
            lap = lap + bwd - fwd
        return lap

    for _ in range(steps):
        opt.zero_grad()
        data = torch.mean(sw * torch.sum((interp(delta) - rt) ** 2, dim=1))
        smooth = torch.sum(laplacian(delta) ** 2) / 3.0
        ridge = RIDGE * torch.sum(delta**2) / 3.0
        loss = data + lam * smooth + ridge
        loss.backward()
        opt.step()
    d_np = delta.detach().cpu().numpy().astype(np.float64)
    return np.asarray(lattice_coords(size) + d_np, dtype=np.float64)


def fit_lut(
    x: FloatArray,
    y: FloatArray,
    size: int = 33,
    smoothness: float = 0.15,
    method: Method = "lattice",
    monotonic: bool = True,
    title: str = "",
    seed: int = 0,
    control_size: int = CONTROL_SIZE,
    sample_weight: FloatArray | None = None,
) -> FitResult:
    """Fit a smooth LUT mapping sRGB samples ``x`` (n, 3) to ``y`` (n, 3).

    The lattice and neural solvers optimize a ``control_size``^3 control lattice (exact
    sparse solve, about 0.3 s at 17^3) and upsample it with cubic B-splines; the RBF solver
    is evaluated directly at ``size``. Pass ``control_size=size`` for a full-resolution
    solve (slower: a 33^3 direct solve takes tens of seconds).

    ``sample_weight`` (n,) scales each pair's data-term importance in the lattice and
    neural solvers; the pipeline uses it to hold protected skin tones tightly.
    """
    x = np.asarray(x, dtype=np.float64).reshape(-1, 3)
    y = np.asarray(y, dtype=np.float64).reshape(-1, 3)
    if x.shape != y.shape or x.shape[0] == 0:
        raise ValueError("x and y must be non-empty arrays of the same shape (n, 3)")
    if smoothness < 0:
        raise ValueError("smoothness must be >= 0")
    if not 2 <= size <= 256:
        raise ValueError("size must be in [2, 256]")
    t0 = time.perf_counter()
    if sample_weight is not None:
        sample_weight = np.asarray(sample_weight, dtype=np.float64).reshape(-1)
        if sample_weight.shape[0] != x.shape[0] or np.any(sample_weight < 0):
            raise ValueError("sample_weight must be non-negative with one entry per sample")
        if not np.any(sample_weight > 0):
            raise ValueError("sample_weight must have at least one positive entry")
    if not 2 <= control_size <= 65:
        raise ValueError("control_size must be in [2, 65]")
    ctrl = min(size, control_size)
    x = np.clip(x, 0.0, 1.0)
    if method == "lattice":
        table = upsample_cubic(_fit_lattice(x, y, ctrl, smoothness, sample_weight), size)
    elif method == "rbf":
        table = _fit_rbf(x, y, size, smoothness)
    elif method == "neural":
        table = upsample_cubic(
            _fit_neural(x, y, ctrl, smoothness, seed=seed, sample_weight=sample_weight), size
        )
    else:
        raise ValueError(f"unknown method {method!r}; use 'lattice', 'rbf' or 'neural'")
    corrections = 0
    if monotonic:
        table, corrections = enforce_neutral_monotonic(table)
    else:
        table = np.clip(table, 0.0, 1.0)
    lut = Lut3D(table, title=title)
    pred = apply_tetrahedral(lut, x)
    rmse = float(np.sqrt(np.mean((pred - np.clip(y, 0, 1)) ** 2)))
    return FitResult(lut, method, rmse, time.perf_counter() - t0, corrections)
