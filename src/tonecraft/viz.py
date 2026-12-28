"""Publication figures (Matplotlib, Agg backend) and the reproducible benchmarks behind them."""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from . import samples
from .color import (
    COLORCHECKER_SRGB,
    SKIN_NAMES,
    SKIN_TONES_SRGB,
    delta_e_2000_srgb,
    srgb_to_oklab,
)
from .cube import Lut3D, apply_image, apply_tetrahedral, apply_trilinear, from_function
from .inspect import gray_ramp, inspect_lut
from .pipeline import ExtractionResult, ExtractOptions, extract_lut
from .presets import PRESETS, preset_lut

FloatArray = NDArray[np.float64]

BG = "#0e1014"
PANEL = "#171a21"
FG = "#e8e6e3"
MUTED = "#9aa0aa"
GRID = "#2a2f3a"
ACCENT = "#f0a35e"
ACCENT2 = "#4fc1c9"
LOOK_COLORS = {
    "reference": "#f0a35e",
    "warm-portra": "#e6b17e",
    "night-halation": "#4fc1c9",
    "crisp-velvia": "#8fd16a",
    "silver-mono": "#c9ccd3",
    "clean-editorial": "#f3e9d8",
    "moody-cinema": "#7b8fb8",
}


def _mpl() -> Any:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "figure.facecolor": BG,
            "axes.facecolor": PANEL,
            "axes.edgecolor": GRID,
            "axes.labelcolor": FG,
            "axes.titlecolor": FG,
            "text.color": FG,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "grid.color": GRID,
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "legend.frameon": False,
            "savefig.facecolor": BG,
        }
    )
    return plt


@dataclass
class DemoLooks:
    """The looks shown in the figures: one extracted reference look plus the presets."""

    reference_name: str
    reference_image: FloatArray
    extracted: ExtractionResult
    unprotected: ExtractionResult
    luts: dict[str, Lut3D] = field(default_factory=dict)


def build_demo_looks(reference: str = "teal-orange", quick: bool = False) -> DemoLooks:
    """Extract the reference look (with and without skin protection) and bake presets."""
    ref = samples.reference(reference, 320, 480)
    samples_n = 20_000 if quick else 60_000
    iters = 16 if quick else 24
    extracted = extract_lut(
        None,
        [ref],
        ExtractOptions(title=f"{reference} (extracted)", max_samples=samples_n, iterations=iters),
    )
    unprotected = extract_lut(
        None, [ref], ExtractOptions(protect_skin=0.0, max_samples=samples_n, iterations=iters)
    )
    luts = {"reference": extracted.lut}
    luts.update({name: preset_lut(name) for name in PRESETS})
    return DemoLooks(reference, ref, extracted, unprotected, luts)


def _patch_card(rgb: FloatArray, cell: int = 24) -> FloatArray:
    card = np.full((4 * cell + 6, 6 * cell + 8, 3), 0.08)
    for i, c in enumerate(rgb):
        r, k = divmod(i, 6)
        y0, x0 = 2 + r * cell, 2 + k * cell
        card[y0 + 2 : y0 + cell - 1, x0 + 2 : x0 + cell - 1] = c
    return card


def figure_before_after(looks: DemoLooks, path: str | os.PathLike[str], scale: float = 1.0) -> Path:
    """Grid of scenes x looks, plus a ColorChecker card row."""
    plt = _mpl()
    h, w = int(260 * scale), int(390 * scale)
    scenes = {
        "Golden-hour portrait": samples.portrait(h, w, seed=2, skin_type=3),
        "Landscape": samples.landscape(h, w, seed=3),
        "Neon street": samples.neon(h, w, seed=4),
    }
    cols = ["original", *looks.luts]
    titles = {
        "original": "Original",
        "reference": f"Reference look\n({looks.reference_name}, extracted)",
    }
    fig, axes = plt.subplots(
        len(scenes) + 1, len(cols), figsize=(2.6 * len(cols), 2.0 * (len(scenes) + 1) + 0.6)
    )
    for r, (sname, img) in enumerate(scenes.items()):
        for c, look in enumerate(cols):
            ax = axes[r, c]
            out = img if look == "original" else apply_image(looks.luts[look], img)
            ax.imshow(out, interpolation="lanczos")
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            if r == 0:
                ax.set_title(titles.get(look, look), fontsize=10.5)
            if c == 0:
                ax.set_ylabel(sname, fontsize=10, color=MUTED)
    for c, look in enumerate(cols):
        ax = axes[-1, c]
        patches = (
            COLORCHECKER_SRGB
            if look == "original"
            else apply_tetrahedral(looks.luts[look], COLORCHECKER_SRGB)
        )
        ax.imshow(_patch_card(np.clip(patches, 0, 1)), interpolation="nearest")
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
        if look != "original":
            de = float(np.mean(delta_e_2000_srgb(COLORCHECKER_SRGB, np.clip(patches, 0, 1))))
            ax.set_xlabel(f"mean \u0394E00 {de:.1f}", color=MUTED, fontsize=9)
        else:
            ax.set_ylabel("ColorChecker", fontsize=10, color=MUTED)
    inset = axes[0, 1].inset_axes((0.68, 0.62, 0.3, 0.36))
    inset.imshow(looks.reference_image)
    inset.set_xticks([])
    inset.set_yticks([])
    for s in inset.spines.values():
        s.set_edgecolor(ACCENT)
        s.set_linewidth(1.5)
    fig.suptitle(
        "tonecraft looks: a reference-photo colour match plus six curated looks",
        fontsize=13,
        fontweight="bold",
        y=0.995,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(p, dpi=150)
    plt.close(fig)
    return p


def smoothness_sweep(
    reference: FloatArray, values: tuple[float, ...] = (0.0, 0.01, 0.03, 0.1, 0.15, 0.3, 1.0)
) -> list[dict[str, float]]:
    """Curvature, banding risk and fit error of extracted LUTs across smoothness values."""
    rows = []
    for s in values:
        res = extract_lut(None, [reference], ExtractOptions(smoothness=s, max_samples=30_000))
        rep = inspect_lut(res.lut)
        rows.append(
            {
                "smoothness": s,
                "curvature_rms": rep.curvature_rms,
                "banding_risk": rep.banding_risk,
                "fit_rmse": res.fit.rmse,
            }
        )
    return rows


def figure_diagnostics(
    looks: DemoLooks, path: str | os.PathLike[str], sweep: list[dict[str, float]] | None = None
) -> Path:
    """Tone curves, OKLab vector shifts, skin dE with/without protection, smoothness sweep."""
    plt = _mpl()
    fig, axes = plt.subplots(2, 2, figsize=(13, 10))

    # (a) Tone curves.
    ax = axes[0, 0]
    ramp = gray_ramp(256)
    lin = srgb_to_oklab(ramp)[:, 0]
    ax.plot(lin, lin, "--", color=MUTED, lw=1, label="identity")
    for name, lut in looks.luts.items():
        out = srgb_to_oklab(np.clip(apply_tetrahedral(lut, ramp), 0, 1))[:, 0]
        ax.plot(lin, out, color=LOOK_COLORS.get(name, ACCENT), lw=2, label=name)
    ax.set_title("Neutral tone curves (OKLab L)")
    ax.set_xlabel("input lightness")
    ax.set_ylabel("output lightness")
    ax.grid(True, alpha=0.5)
    ax.legend(loc="upper left", fontsize=9)

    # (b) OKLab chromaticity shifts of the extracted look.
    ax = axes[0, 1]
    lut = looks.luts["reference"]
    src = np.concatenate([COLORCHECKER_SRGB[:18], SKIN_TONES_SRGB[:6]])
    out = np.clip(apply_tetrahedral(lut, src), 0, 1)
    a0, a1 = srgb_to_oklab(src), srgb_to_oklab(out)
    for i in range(src.shape[0]):
        ax.annotate(
            "",
            xy=(a1[i, 1], a1[i, 2]),
            xytext=(a0[i, 1], a0[i, 2]),
            arrowprops={"arrowstyle": "-|>", "color": FG, "lw": 0.9, "alpha": 0.75},
        )
    ax.scatter(a0[:, 1], a0[:, 2], c=src, s=70, edgecolors=FG, linewidths=0.6, zorder=3)
    ax.scatter(a1[:, 1], a1[:, 2], c=out, s=40, marker="s", edgecolors=BG, zorder=3)
    ax.scatter(
        a0[18:, 1],
        a0[18:, 2],
        s=150,
        facecolors="none",
        edgecolors=ACCENT,
        lw=1.2,
        label="skin patches (Fitzpatrick I-VI)",
    )
    ax.axhline(0, color=GRID)
    ax.axvline(0, color=GRID)
    ax.set_title(f"OKLab chroma shifts: {looks.reference_name} look")
    ax.set_xlabel("a (green - red)")
    ax.set_ylabel("b (blue - yellow)")
    ax.legend(loc="lower right", fontsize=9)
    ax.set_aspect("equal", adjustable="datalim")

    # (c) Skin-tone dE with vs without protection.
    ax = axes[1, 0]
    de_free = delta_e_2000_srgb(
        SKIN_TONES_SRGB, np.clip(apply_tetrahedral(looks.unprotected.lut, SKIN_TONES_SRGB), 0, 1)
    )
    de_safe = delta_e_2000_srgb(
        SKIN_TONES_SRGB, np.clip(apply_tetrahedral(looks.extracted.lut, SKIN_TONES_SRGB), 0, 1)
    )
    x = np.arange(len(SKIN_NAMES))
    ax.bar(
        x - 0.2, de_free, 0.4, color="#ef6f6c", label=f"no protection (mean {de_free.mean():.1f})"
    )
    ax.bar(
        x + 0.2,
        de_safe,
        0.4,
        color="#7fd18b",
        label=(
            f"--protect-skin {looks.extracted.options.protect_skin:g}"
            f" (mean {float(np.mean(de_safe)):.1f})"
        ),
    )
    for i, c in enumerate(SKIN_TONES_SRGB):
        ax.add_patch(plt.Rectangle((i - 0.4, -2.6), 0.8, 1.8, color=c, clip_on=False))
    ax.set_xticks(x)
    ax.set_xticklabels(
        [n.replace("Fitzpatrick ", "") for n in SKIN_NAMES], rotation=40, ha="right", fontsize=8.5
    )
    ax.set_ylim(-3, max(float(np.max(de_free)), float(np.max(de_safe))) * 1.15)
    ax.set_ylabel("CIEDE2000 shift")
    ax.set_title("Skin-tone drift under a strong teal-and-orange grade")
    ax.legend(loc="upper left", fontsize=9)
    ax.grid(True, axis="y", alpha=0.5)

    # (d) Smoothness regularization sweep.
    ax = axes[1, 1]
    rows = sweep if sweep is not None else smoothness_sweep(looks.reference_image)
    s = np.array([r["smoothness"] for r in rows])
    floor = float(np.min(s[s > 0])) / 3 if np.any(s > 0) else 1e-3
    xs = np.where(s == 0, floor, s)
    curv = np.array([r["curvature_rms"] for r in rows])
    rmse = np.array([r["fit_rmse"] for r in rows])
    ax.plot(xs, curv, "o-", color=ACCENT, lw=2, label="lattice curvature RMS")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("--smoothness (0 plotted at far left)")
    ax.set_ylabel("curvature RMS (banding driver)", color=ACCENT)
    ax2 = ax.twinx()
    ax2.plot(xs, rmse, "s--", color=ACCENT2, lw=1.8, label="fit RMSE vs transported colours")
    ax2.set_ylabel("fit RMSE", color=ACCENT2)
    ax2.tick_params(colors=MUTED)
    for sp in ax2.spines.values():
        sp.set_edgecolor(GRID)
    ax.axvline(0.15, color=MUTED, ls=":", lw=1)
    ax.text(0.16, float(np.max(curv)) * 0.7, "default 0.15", color=MUTED, fontsize=9)
    ax.set_title("Laplacian regularization: smoothness vs fidelity")
    lines = ax.get_lines()[:1] + ax2.get_lines()[:1]
    ax.legend(lines, [str(ln.get_label()) for ln in lines], loc="upper right", fontsize=9)
    ax.grid(True, alpha=0.4)

    fig.suptitle("tonecraft LUT diagnostics", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(p, dpi=150)
    plt.close(fig)
    return p


def interpolation_benchmark(sizes: tuple[int, ...] = (17, 33, 65)) -> dict[str, Any]:
    """Accuracy of trilinear vs tetrahedral against the analytic look they approximate."""
    fn = PRESETS["crisp-velvia"]
    rng = np.random.default_rng(0)
    rand = rng.uniform(0, 1, size=(20_000, 3))
    ramp = gray_ramp(1024)
    truth_rand, truth_ramp = fn(rand), fn(ramp)
    out: dict[str, Any] = {"sizes": list(sizes), "random": {}, "ramp": {}, "ramp_tint": {}}
    for interp, f in (("trilinear", apply_trilinear), ("tetrahedral", apply_tetrahedral)):
        out["random"][interp] = []
        out["ramp"][interp] = []
        for n in sizes:
            lut = from_function(fn, n)
            out["random"][interp].append(
                float(np.mean(delta_e_2000_srgb(truth_rand, np.clip(f(lut, rand), 0, 1))))
            )
            out["ramp"][interp].append(
                float(np.mean(delta_e_2000_srgb(truth_ramp, np.clip(f(lut, ramp), 0, 1))))
            )
    # Gray-ramp tint: the velvia lattice keeps neutral nodes exactly neutral, so any tint on
    # grays comes from the interpolator mixing in off-axis (saturated) nodes.
    lut17 = from_function(fn, 17)
    for interp, f in (("trilinear", apply_trilinear), ("tetrahedral", apply_tetrahedral)):
        lab = srgb_to_oklab(np.clip(f(lut17, ramp), 0, 1))
        out["ramp_tint"][interp] = np.hypot(lab[:, 1], lab[:, 2]).tolist()
    return out


def throughput_benchmark(megapixels: float = 4.0, repeats: int = 3) -> dict[str, float]:
    """Apply throughput (MP/s) per interpolator and extraction time per lattice size."""
    side = int(np.sqrt(megapixels * 1e6 / 1.5))
    img = samples.landscape(side, int(side * 1.5), seed=9)
    lut = preset_lut("warm-portra", 33)
    res: dict[str, float] = {}
    for interp in ("trilinear", "tetrahedral"):
        best = np.inf
        for _ in range(repeats):
            t0 = time.perf_counter()
            apply_image(lut, img, interp=interp)  # type: ignore[arg-type]
            best = min(best, time.perf_counter() - t0)
        res[f"apply_{interp}_mps"] = img.shape[0] * img.shape[1] / 1e6 / best
    ref = samples.reference("teal-orange", 320, 480)
    for n in (17, 33, 65):
        t0 = time.perf_counter()
        extract_lut(None, [ref], ExtractOptions(size=n))
        res[f"extract_{n}_s"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    extract_lut(None, [ref], ExtractOptions(size=33, method="rbf"))
    res["extract_33_rbf_s"] = time.perf_counter() - t0
    return res


def figure_benchmark(
    path: str | os.PathLike[str],
    interp: dict[str, Any] | None = None,
    speed: dict[str, float] | None = None,
) -> Path:
    """Trilinear vs tetrahedral accuracy and tonecraft throughput."""
    plt = _mpl()
    interp = interp or interpolation_benchmark()
    speed = speed or throughput_benchmark()
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    colors = {"trilinear": "#ef6f6c", "tetrahedral": "#7fd18b"}

    ax = axes[0]
    sizes = interp["sizes"]
    x = np.arange(len(sizes))
    for k, (interp_name, off) in enumerate((("trilinear", -0.2), ("tetrahedral", 0.2))):
        vals = interp["ramp"][interp_name]
        ax.bar(
            x + off, vals, 0.38, color=colors[interp_name], label=f"{interp_name} (neutral ramp)"
        )
        rnd = interp["random"][interp_name]
        ax.plot(
            x + off,
            rnd,
            "o",
            color=FG if k else MUTED,
            ms=6,
            label=f"{interp_name} (random colours)",
        )
    ax.set_xticks(x)
    ax.set_xticklabels([f"{n}\u00b3" for n in sizes])
    ax.set_ylabel("mean \u0394E00 vs analytic look")
    ax.set_title("Interpolation error (crisp-velvia look)")
    ax.legend(fontsize=8.5)
    ax.grid(True, axis="y", alpha=0.4)

    ax = axes[1]
    t = np.linspace(0, 1, len(interp["ramp_tint"]["trilinear"]))
    for name in ("trilinear", "tetrahedral"):
        ax.plot(
            t, np.asarray(interp["ramp_tint"][name]) * 100, color=colors[name], lw=2, label=name
        )
    ax.set_xlabel("gray input level")
    ax.set_ylabel("tint on gray inputs (OKLab chroma x 100)")
    ax.set_title("17\u00b3 velvia LUT: trilinear tints neutral grays")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.4)

    ax = axes[2]
    labels = ["apply\ntrilinear", "apply\ntetrahedral"]
    vals = [speed["apply_trilinear_mps"], speed["apply_tetrahedral_mps"]]
    bars = ax.bar(labels, vals, color=[colors["trilinear"], colors["tetrahedral"]])
    for b, v in zip(bars, vals, strict=True):
        ax.text(
            b.get_x() + b.get_width() / 2, v, f"{v:.1f} MP/s", ha="center", va="bottom", fontsize=9
        )
    ax.set_ylabel("megapixels / second (NumPy, 1 thread)")
    ax3 = ax.twinx()
    ex_labels = ["17\u00b3", "33\u00b3", "65\u00b3", "33\u00b3 rbf"]
    ex_vals = [
        speed["extract_17_s"],
        speed["extract_33_s"],
        speed["extract_65_s"],
        speed["extract_33_rbf_s"],
    ]
    xpos = np.arange(2, 6)
    ax3.bar(xpos, ex_vals, color=ACCENT, alpha=0.85)
    for xp, v in zip(xpos, ex_vals, strict=True):
        ax3.text(xp, v, f"{v:.1f}s", ha="center", va="bottom", fontsize=9)
    ax.set_xticks(list(range(6)))
    ax.set_xticklabels(labels + [f"extract\n{lbl}" for lbl in ex_labels], fontsize=8.5)
    ax3.set_ylabel("end-to-end extraction time (s)", color=ACCENT)
    ax3.tick_params(colors=MUTED)
    for sp in ax3.spines.values():
        sp.set_edgecolor(GRID)
    ax.set_title("Throughput: grading and LUT extraction")
    ax.grid(True, axis="y", alpha=0.3)

    fig.suptitle("tonecraft interpolation and fitting benchmark", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(p, dpi=150)
    plt.close(fig)
    return p


def make_all_figures(out_dir: str | os.PathLike[str], quick: bool = False) -> dict[str, Any]:
    """Build every figure into ``out_dir`` and return the benchmark numbers."""
    out = Path(out_dir)
    looks = build_demo_looks(quick=quick)
    figure_before_after(looks, out / "before_after_grades.png", scale=0.6 if quick else 1.0)
    sweep = smoothness_sweep(
        looks.reference_image,
        (0.0, 0.03, 0.15, 1.0) if quick else (0.0, 0.01, 0.03, 0.1, 0.15, 0.3, 1.0),
    )
    figure_diagnostics(looks, out / "lut_diagnostics_dashboard.png", sweep)
    interp = interpolation_benchmark((17, 33) if quick else (17, 33, 65))
    speed = throughput_benchmark(1.0 if quick else 4.0, repeats=1 if quick else 3)
    figure_benchmark(out / "interpolation_and_fit_benchmark.png", interp, speed)
    skin = {
        "unprotected_mean": inspect_lut(looks.unprotected.lut).skin_de_mean,
        "protected_mean": inspect_lut(looks.extracted.lut).skin_de_mean,
    }
    from .figures import (
        auto_calibration_benchmark,
        figure_auto_calibrate,
        figure_recommender,
        figure_shoot_consistency,
        shoot_benchmark,
    )

    auto = auto_calibration_benchmark(*((120, 180) if quick else (200, 300)))
    figure_auto_calibrate(out / "auto_calibrate.png", auto, scale=0.6 if quick else 1.0)
    shoot = shoot_benchmark(n=4 if quick else 6)
    figure_shoot_consistency(out / "shoot_consistency.png", shoot, n=4 if quick else 6)
    figure_recommender(out / "look_recommender.png", scale=0.6 if quick else 1.0)
    return {
        "interp": interp,
        "speed": speed,
        "sweep": sweep,
        "skin": skin,
        "extract": looks.extracted.summary(),
        "auto": auto,
        "shoot": shoot,
    }
