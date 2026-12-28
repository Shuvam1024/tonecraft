"""End-to-end demo used by ``tonecraft demo`` and CI."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from . import samples
from .cube import apply_image, write_cube
from .imageio import save_image
from .inspect import inspect_lut
from .palette import extract_palette
from .pipeline import ExtractOptions, extract_lut
from .presets import PRESET_DESCRIPTIONS, preset_lut
from .viewer import make_entry, write_viewer


def run_demo(out: Path, quick: bool = False, figures: bool = True) -> dict[str, Any]:
    """Generate scenes, extract a reference look, grade, inspect, plot and build the viewer."""
    out.mkdir(parents=True, exist_ok=True)
    h, w = (360, 540) if quick else (720, 1080)
    scenes = {
        "portrait": samples.portrait(h, w, seed=2, skin_type=3),
        "landscape": samples.landscape(h, w, seed=3),
        "neon": samples.neon(h, w, seed=4),
        "colorchecker": samples.colorchecker(h, w, seed=5),
    }
    ref = samples.reference("teal-orange", h // 2, w // 2)
    for name, img in scenes.items():
        save_image(out / "scenes" / f"{name}.jpg", img)
    save_image(out / "scenes" / "reference_teal-orange.jpg", ref)

    opts = ExtractOptions(
        title="teal-orange (extracted)",
        max_samples=20_000 if quick else 60_000,
        iterations=16 if quick else 24,
    )
    extracted = extract_lut(None, [ref], opts)
    looks = {"teal-orange-extracted": extracted.lut}
    looks.update({name: preset_lut(name) for name in PRESET_DESCRIPTIONS})

    reports: dict[str, Any] = {}
    for name, lut in looks.items():
        write_cube(lut, out / "luts" / f"{name}.cube")
        rep = inspect_lut(lut)
        reports[name] = rep.to_dict()
        (out / "reports").mkdir(parents=True, exist_ok=True)
        (out / "reports" / f"{name}.txt").write_text(rep.format_text() + "\n", encoding="utf-8")
        for sname, img in scenes.items():
            save_image(out / "graded" / name / f"{sname}.jpg", apply_image(lut, img))
    (out / "reports" / "all.json").write_text(json.dumps(reports, indent=2), encoding="utf-8")
    pal = extract_palette([ref], n_colors=6)
    (out / "reports" / "reference_palette.json").write_text(
        json.dumps(pal.to_dict(), indent=2), encoding="utf-8"
    )

    descriptions = {
        "teal-orange-extracted": "learned from one reference photo by tonecraft extract"
    }
    descriptions.update(PRESET_DESCRIPTIONS)
    entries = []
    for name, lut in looks.items():
        for sname in ("portrait", "landscape", "neon"):
            entries.append(
                make_entry(f"{name} / {sname}", scenes[sname], lut, description=descriptions[name])
            )
    viewer = write_viewer(entries, out / "viewer.html", title="tonecraft demo looks")

    summary: dict[str, Any] = {
        "viewer": str(viewer),
        "luts": len(looks),
        "extraction": extracted.summary(),
        "reference_palette": [c.hex for c in pal.colors],
        "verdicts": {k: v["verdict"] for k, v in reports.items()},
    }
    if figures:
        from .viz import make_all_figures

        bench = make_all_figures(out / "figures", quick=quick)
        summary["speed"] = {k: round(v, 2) for k, v in bench["speed"].items()}
        summary["skin_de_mean"] = {k: round(v, 2) for k, v in bench["skin"].items()}
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    return summary
