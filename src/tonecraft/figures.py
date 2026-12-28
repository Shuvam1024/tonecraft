"""Photo-workflow figures and the benchmarks behind them.

* :func:`figure_auto_calibrate` - casted / misexposed photos before and after ``auto``.
* :func:`figure_shoot_consistency` - a drifting shoot before and after ``match-shoot``.
* :func:`figure_recommender` - the top recommended looks for different scenes.

All benchmarks use procedural scenes with known ground truth, so they are reproducible.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from . import samples
from .calibrate import apply_cast, auto_calibrate
from .color import delta_e_2000_srgb, srgb_to_oklab
from .harmonize import harmonize_shoot
from .recipe import Recipe
from .scene import analyze_scene, recommend_looks

FloatArray = NDArray[np.float64]

#: Simulated camera errors: name -> (linear RGB gains, EV error).
CASTS: dict[str, tuple[tuple[float, float, float], float]] = {
    "tungsten, -0.8 EV": ((1.35, 1.0, 0.62), -0.8),
    "shade, +0.5 EV": ((0.82, 1.0, 1.28), 0.5),
    "fluorescent green": ((0.92, 1.12, 0.9), 0.0),
    "magenta, -0.5 EV": ((1.08, 0.88, 1.1), -0.5),
    "tungsten": ((1.35, 1.0, 0.62), 0.0),
    "shade, -0.8 EV": ((0.82, 1.0, 1.28), -0.8),
}


def _clean_axes(ax: Any) -> None:
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def _save(fig: Any, plt: Any, path: str | os.PathLike[str]) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(p, dpi=150)
    plt.close(fig)
    return p


# ------------------------------------------------------------------------------ benchmarks


def auto_calibration_benchmark(h: int = 200, w: int = 300) -> dict[str, Any]:
    """Consistency of ``auto`` under camera errors, and the golden-hour guard.

    For every scene and simulated camera error, compare the casted photo to the original
    (how far off the camera was) and the auto-calibrated casted photo to the
    auto-calibrated original (how much of the error ``auto`` removes). Also measure how
    much golden-hour warmth (mean OKLab b) survives with and without the warm-scene guard.
    """
    scenes = ("portrait", "landscape", "colorchecker", "neon")
    before: list[float] = []
    after: list[float] = []
    per_scene: dict[str, list[float]] = {}
    for name in scenes:
        base = samples.scene(name, h, w, seed=3)
        ref = auto_calibrate(base).image
        for gains, ev in CASTS.values():
            c = apply_cast(base, gains, ev)
            d0 = float(delta_e_2000_srgb(c, base).mean())
            d1 = float(delta_e_2000_srgb(auto_calibrate(c).image, ref).mean())
            before.append(d0)
            after.append(d1)
            per_scene.setdefault(name, []).extend([d0, d1])
    golden = samples.landscape(h, w, seed=3)  # warm low-sun glow with blue sky fill
    b0 = float(srgb_to_oklab(golden)[..., 2].mean())
    from .calibrate import apply_calibration, estimate_calibration

    guarded = apply_calibration(golden, estimate_calibration(golden)[0])
    unguarded = apply_calibration(golden, estimate_calibration(golden, warm_guard=False)[0])
    return {
        "de_before_mean": float(np.mean(before)),
        "de_after_mean": float(np.mean(after)),
        "n_cases": len(before),
        "warmth_kept_guard": float(srgb_to_oklab(guarded)[..., 2].mean() / b0),
        "warmth_kept_no_guard": float(srgb_to_oklab(unguarded)[..., 2].mean() / b0),
        "per_scene": {
            k: {"before": float(np.mean(v[0::2])), "after": float(np.mean(v[1::2]))}
            for k, v in per_scene.items()
        },
    }


def drifting_shoot(
    n: int = 6, h: int = 200, w: int = 300, seed: int = 7, kind: str = "portrait"
) -> tuple[list[FloatArray], list[FloatArray], list[tuple[tuple[float, float, float], float]]]:
    """Frames of one shoot with random auto-WB and auto-exposure drift (plus ground truth)."""
    rng = np.random.default_rng(seed)
    if kind == "portrait":
        bases = [samples.portrait(h, w, seed=i, skin_type=3) for i in range(n)]
    else:
        bases = [samples.landscape(h, w, seed=i) for i in range(n)]
    shots, params = [], []
    for b in bases:
        g = np.exp(rng.normal(0.0, [0.12, 0.0, 0.18]))
        ev = float(rng.normal(0.0, 0.5))
        gains = (float(g[0]), float(g[1]), float(g[2]))
        shots.append(apply_cast(b, gains, ev))
        params.append((gains, ev))
    return bases, shots, params


def shoot_benchmark(n: int = 6, h: int = 200, w: int = 300) -> dict[str, Any]:
    """Ground-truth consistency of ``match-shoot`` (anchor = first frame).

    The ideal result for frame i is its scene shot with the anchor's camera settings, so
    we report mean CIEDE2000 to that truth before and after harmonization.
    """
    out: dict[str, Any] = {}
    for kind in ("portrait", "landscape"):
        bases, shots, params = drifting_shoot(n, h, w, kind=kind)
        truth = [apply_cast(b, params[0][0], params[0][1]) for b in bases]
        res = harmonize_shoot(shots, anchor_index=0)
        d0 = [
            float(delta_e_2000_srgb(s, t).mean()) for s, t in zip(shots[1:], truth[1:], strict=True)
        ]
        d1 = [
            float(delta_e_2000_srgb(s, t).mean())
            for s, t in zip(res.images[1:], truth[1:], strict=True)
        ]
        out[kind] = {
            "de_before": float(np.mean(d0)),
            "de_after": float(np.mean(d1)),
            "cct_std_before": res.spread_before["cct_std_k"],
            "cct_std_after": res.spread_after["cct_std_k"],
            "ev_std_before": res.spread_before["exposure_std_ev"],
            "ev_std_after": res.spread_after["exposure_std_ev"],
        }
    return out


# ------------------------------------------------------------------------------ figures


def figure_auto_calibrate(
    path: str | os.PathLike[str], bench: dict[str, Any] | None = None, scale: float = 1.0
) -> Path:
    from .viz import ACCENT, ACCENT2, MUTED, _mpl

    plt = _mpl()
    h, w = int(240 * scale), int(360 * scale)
    rows = [
        ("Golden-hour portrait", samples.portrait(h, w, seed=2, skin_type=4), "shade, -0.8 EV"),
        ("Landscape", samples.landscape(h, w, seed=3), "tungsten, -0.8 EV"),
        ("Indoor portrait", samples.portrait(h, w, seed=4, skin_type=5), "tungsten, -0.8 EV"),
    ]
    fig = plt.figure(figsize=(15.5, 3.0 * len(rows) + 0.7))
    gs = fig.add_gridspec(len(rows), 4, width_ratios=(1, 1, 1, 1.25), wspace=0.06, hspace=0.12)
    for r, (label, img, cast) in enumerate(rows):
        gains, ev = CASTS[cast]
        bad = apply_cast(img, gains, ev)
        res = auto_calibrate(bad)
        for c, (im, title) in enumerate(
            (
                (img, "Original scene"),
                (bad, f"Camera got it wrong ({cast})"),
                (res.image, "tonecraft auto"),
            )
        ):
            ax = fig.add_subplot(gs[r, c])
            ax.imshow(im, interpolation="lanczos")
            _clean_axes(ax)
            if r == 0:
                ax.set_title(title, fontsize=10.5)
            if c == 0:
                ax.set_ylabel(label, color=MUTED, fontsize=10)
            if c == 2:
                ax.set_title(title if r == 0 else "", fontsize=10.5, color=ACCENT)
        ax = fig.add_subplot(gs[r, 3])
        _clean_axes(ax)
        ax.set_facecolor("none")
        text = "\n".join("- " + line for line in res.report[:5])
        ax.text(0.02, 0.95, "Audit", color=ACCENT2, fontsize=10, fontweight="bold", va="top")
        ax.text(0.02, 0.82, text, color="#d7d7db", fontsize=8.6, va="top", wrap=True)
    sub = ""
    if bench:
        sub = (
            f"   |   {bench['n_cases']} camera-error cases: error vs ground truth "
            f"{bench['de_before_mean']:.1f} -> {bench['de_after_mean']:.1f} dE00 mean; "
            f"golden-hour warmth kept {100 * bench['warmth_kept_guard']:.0f}% "
            f"(vs {100 * bench['warmth_kept_no_guard']:.0f}% without the guard)"
        )
    fig.suptitle("One-click auto calibration" + sub, fontsize=12, fontweight="bold", y=0.995)
    fig.subplots_adjust(left=0.03, right=0.99, top=0.93, bottom=0.02)
    return _save(fig, plt, path)


def figure_shoot_consistency(
    path: str | os.PathLike[str], bench: dict[str, Any] | None = None, n: int = 6
) -> Path:
    from .viz import ACCENT, ACCENT2, MUTED, _mpl

    plt = _mpl()
    _, shots, _ = drifting_shoot(n, 200, 300, kind="portrait")
    res = harmonize_shoot(shots, anchor_index=0)
    fig = plt.figure(figsize=(2.3 * n + 5.0, 5.0))
    gs = fig.add_gridspec(2, n + 2, width_ratios=[1] * n + [0.35, 2.0], wspace=0.04, hspace=0.12)
    for i in range(n):
        for r, (imgs, label) in enumerate(
            ((shots, "Straight from camera"), (res.images, "match-shoot"))
        ):
            ax = fig.add_subplot(gs[r, i])
            ax.imshow(imgs[i], interpolation="lanczos")
            _clean_axes(ax)
            if i == 0:
                ax.set_ylabel(label, color=ACCENT if r else MUTED, fontsize=10)
                if r == 0:
                    ax.set_title("anchor", fontsize=9, color=ACCENT2)
            elif r == 0:
                c = res.corrections[i]
                ax.set_title(
                    f"WB {-c.cct_shift:+.0f}K\n{c.exposure_ev:+.2f} EV", fontsize=8, color=MUTED
                )
    ax = fig.add_subplot(gs[:, n + 1])
    if bench:
        kinds = list(bench)
        x = np.arange(len(kinds))
        b = [bench[k]["de_before"] for k in kinds]
        a = [bench[k]["de_after"] for k in kinds]
        ax.bar(x - 0.18, b, 0.36, color="#e46f6f", label="before")
        ax.bar(x + 0.18, a, 0.36, color="#7cc68a", label="after match-shoot")
        for xi, (bv, av) in enumerate(zip(b, a, strict=True)):
            ax.text(xi - 0.18, bv + 0.15, f"{bv:.1f}", ha="center", fontsize=8.5)
            ax.text(xi + 0.18, av + 0.15, f"{av:.1f}", ha="center", fontsize=8.5)
        ax.set_xticks(x, [f"{k} shoot" for k in kinds])
        ax.set_ylabel("mean dE00 to ground truth")
        ax.set_ylim(0, 1.35 * max(b))
        ax.legend(loc="upper right", fontsize=8.5)
        ax.set_title("Consistency vs ground truth", fontsize=10.5)
    else:
        _clean_axes(ax)
    fig.suptitle(
        "Shoot-wide consistency: camera auto-WB and exposure drift removed in one command",
        fontsize=12,
        fontweight="bold",
        y=0.99,
    )
    fig.subplots_adjust(left=0.03, right=0.985, top=0.83, bottom=0.08)
    return _save(fig, plt, path)


def figure_recommender(path: str | os.PathLike[str], top: int = 3, scale: float = 1.0) -> Path:
    from .viz import ACCENT, MUTED, _mpl

    plt = _mpl()
    h, w = int(220 * scale), int(330 * scale)
    scenes = {
        "Portrait": samples.portrait(h, w, seed=1, skin_type=3),
        "Landscape": samples.landscape(h, w, seed=3),
        "Night street": samples.neon(h, w, seed=4),
    }
    fig, axes = plt.subplots(
        len(scenes), top + 1, figsize=(3.1 * (top + 1), 2.45 * len(scenes) + 0.6)
    )
    for r, (label, img) in enumerate(scenes.items()):
        analysis = analyze_scene(img)
        recs = recommend_looks(img, top=top, analysis=analysis)
        ax = axes[r, 0]
        ax.imshow(img, interpolation="lanczos")
        _clean_axes(ax)
        ax.set_ylabel(label, color=MUTED, fontsize=10)
        ax.set_xlabel(f"{analysis.mood}", color=MUTED, fontsize=8.5)
        if r == 0:
            ax.set_title("Photo", fontsize=10.5)
        for c, rec in enumerate(recs, start=1):
            ax = axes[r, c]
            ax.imshow(Recipe(look=rec.look).render(img), interpolation="lanczos")
            _clean_axes(ax)
            color = ACCENT if c == 1 else "#e8e6e3"
            ax.set_title(f"#{c} {rec.look}  ({rec.score:.0f})", fontsize=10, color=color)
            reason = rec.reasons[0][2:] if rec.reasons else ""
            ax.set_xlabel(reason, color=MUTED, fontsize=8.5)
    fig.suptitle("Scene-aware look recommendations", fontsize=12, fontweight="bold", y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    return _save(fig, plt, path)
