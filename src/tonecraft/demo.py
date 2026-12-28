"""End-to-end demo used by ``tonecraft demo`` and CI.

Runs every workflow on built-in procedural scenes: auto calibration of photos with simulated
camera errors, shoot-wide consistency, scene-aware look suggestions, looks and mixes, a
reference-photo colour match, the optional ``.cube`` export, figures and an offline viewer.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from . import samples
from .calibrate import apply_cast, auto_calibrate
from .cube import write_cube
from .figures import CASTS, drifting_shoot
from .harmonize import harmonize_shoot
from .imageio import save_image
from .inspect import inspect_lut
from .looks import LOOKS, look_lattice
from .mixer import Mix, SplitTone
from .palette import extract_palette
from .recipe import Recipe, learn_match
from .scene import analyze_scene, recommend_looks
from .viewer import make_pair_entry, write_viewer


def run_demo(out: Path, quick: bool = False, figures: bool = True) -> dict[str, Any]:
    """Run every workflow and write photos, reports, LUTs, figures and ``viewer.html``."""
    out.mkdir(parents=True, exist_ok=True)
    h, w = (300, 450) if quick else (640, 960)
    scenes = {
        "portrait": samples.portrait(h, w, seed=2, skin_type=3),
        "landscape": samples.landscape(h, w, seed=3),
        "neon": samples.neon(h, w, seed=4),
        "colorchecker": samples.colorchecker(h, w, seed=5),
    }
    for name, img in scenes.items():
        save_image(out / "scenes" / f"{name}.jpg", img)
    entries = []
    summary: dict[str, Any] = {}

    # 1. auto calibration of photos the camera got wrong
    auto_reports: dict[str, Any] = {}
    for (name, img), cast in zip(scenes.items(), list(CASTS)[:4], strict=True):
        gains, ev = CASTS[cast]
        bad = apply_cast(img, gains, ev)
        res = auto_calibrate(bad)
        save_image(out / "auto" / f"{name}_camera.jpg", bad)
        save_image(out / "auto" / f"{name}_auto.jpg", res.image)
        auto_reports[name] = {"camera_error": cast, **res.to_dict()}
        entries.append(
            make_pair_entry(f"auto / {name} ({cast})", bad, res.image, "; ".join(res.report))
        )
    (out / "reports").mkdir(parents=True, exist_ok=True)
    (out / "reports" / "auto.json").write_text(json.dumps(auto_reports, indent=2), encoding="utf-8")
    summary["auto"] = {k: v["report"][0] for k, v in auto_reports.items()}

    # 2. shoot-wide consistency
    _, shots, _ = drifting_shoot(4 if quick else 6, h // 2, w // 2)
    shoot = harmonize_shoot(
        shots, anchor_index=0, names=[f"frame_{i + 1}" for i in range(len(shots))]
    )
    for i, (a, b) in enumerate(zip(shots, shoot.images, strict=True)):
        save_image(out / "shoot" / "camera" / f"frame_{i + 1}.jpg", a)
        save_image(out / "shoot" / "matched" / f"frame_{i + 1}.jpg", b)
        entries.append(
            make_pair_entry(f"match-shoot / frame {i + 1}", a, b, shoot.corrections[i].describe())
        )
    (out / "reports" / "shoot.json").write_text(
        json.dumps(shoot.to_dict(), indent=2), encoding="utf-8"
    )
    summary["shoot"] = shoot.report[-1]

    # 3. scene-aware suggestions and looks
    suggestions: dict[str, Any] = {}
    for name in ("portrait", "landscape", "neon"):
        img = scenes[name]
        analysis = analyze_scene(img)
        recs = recommend_looks(img, analysis=analysis)
        suggestions[name] = {"analysis": analysis.to_dict(), "ranking": [r.to_dict() for r in recs]}
        best = recs[0]
        graded = Recipe(look=best.look).render(img)
        save_image(out / "looks" / f"{name}_{best.look}.jpg", graded)
        entries.append(
            make_pair_entry(
                f"suggested look / {name}: {best.look}", img, graded, "; ".join(best.reasons)
            )
        )
        for look in LOOKS:
            save_image(out / "looks" / "all" / f"{name}_{look}.jpg", Recipe(look=look).render(img))
    (out / "reports" / "suggestions.json").write_text(
        json.dumps(suggestions, indent=2), encoding="utf-8"
    )
    summary["suggested"] = {k: v["ranking"][0]["look"] for k, v in suggestions.items()}

    # 4. selective colour mix
    mix = (
        Mix(
            contrast=0.15,
            vibrance=0.25,
            skin_protect=0.6,
            split=SplitTone(
                shadow_hue=215, shadow_amount=0.35, highlight_hue=70, highlight_amount=0.25
            ),
        )
        .with_band("blues", hue=-8, chroma=1.2)
        .with_band("greens", hue=12, chroma=0.8)
    )
    mixed = Recipe(auto=auto_calibrate(scenes["landscape"]).params, mix=mix).render(
        scenes["landscape"]
    )
    save_image(out / "mix" / "landscape_mix.jpg", mixed)
    entries.append(
        make_pair_entry(
            "mix / landscape", scenes["landscape"], mixed, "auto + blues/greens + split toning"
        )
    )

    # 5. reference-photo colour match
    ref = samples.reference("teal-orange", h // 2, w // 2)
    save_image(out / "scenes" / "reference_teal-orange.jpg", ref)
    match = learn_match([scenes["portrait"]], [ref], fast=quick)
    matched = Recipe(match=match).render(scenes["portrait"])
    save_image(out / "match" / "portrait_teal-orange.jpg", matched)
    entries.append(
        make_pair_entry("match / portrait -> teal-orange reference", scenes["portrait"], matched)
    )
    pal = extract_palette([ref], n_colors=6)
    (out / "reports" / "reference_palette.json").write_text(
        json.dumps(pal.to_dict(), indent=2), encoding="utf-8"
    )

    # 6. optional pro export: .cube files of every look and of the match
    verdicts: dict[str, str] = {}
    for name in LOOKS:
        lut = look_lattice(name)
        write_cube(lut, out / "luts" / f"{name}.cube")
        verdicts[name] = inspect_lut(lut).verdict
    write_cube(match, out / "luts" / "teal-orange-match.cube")
    verdicts["teal-orange-match"] = inspect_lut(match).verdict
    summary["lut_verdicts"] = verdicts

    viewer = write_viewer(entries, out / "viewer.html", title="tonecraft demo")
    summary["viewer"] = str(viewer)
    summary["photos"] = sum(1 for _ in out.rglob("*.jpg"))
    if figures:
        from .viz import make_all_figures

        bench = make_all_figures(out / "figures", quick=quick)
        summary["benchmarks"] = {
            "auto_de": [
                round(bench["auto"]["de_before_mean"], 2),
                round(bench["auto"]["de_after_mean"], 2),
            ],
            "shoot_de": {
                k: [round(v["de_before"], 2), round(v["de_after"], 2)]
                for k, v in bench["shoot"].items()
            },
            "speed": {k: round(v, 2) for k, v in bench["speed"].items()},
        }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    return summary
