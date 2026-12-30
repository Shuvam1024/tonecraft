"""The ``tonecraft`` command-line interface.

Everyday commands work directly on photos (``auto``, ``grade``, ``mix``, ``match``,
``match-shoot``, ``suggest``, ``studio``). LUT files are an optional pro export
(``export-lut``) with a few ``lut`` utilities for working with existing ``.cube`` files.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from . import __version__
from .calibrate import apply_calibration, estimate_calibration
from .cube import apply_image, blend, compose, mix, read_cube, write_cube
from .harmonize import harmonize_shoot
from .imageio import (
    HEIF_EXTENSIONS,
    IMAGE_EXTENSIONS,
    ImageMetadata,
    downscale,
    list_images,
    load_image,
    read_image,
    save_image,
)
from .inspect import inspect_lut
from .looks import LOOKS
from .mixer import BAND_NAMES, BandShift, Mix, SplitTone
from .palette import extract_palette
from .pipeline import load_images, resolve_source
from .recipe import Recipe, guarded_match_strength, learn_match
from .scene import analyze_scene, recommend_looks

ANALYSIS_SIDE = 1024


# ---------------------------------------------------------------------- argument types


def _lut_size(value: str) -> int:
    n = int(value)
    if not 2 <= n <= 256:
        raise argparse.ArgumentTypeError("size must be in [2, 256] (17, 33 or 65 are standard)")
    return n


def _unit(value: str) -> float:
    v = float(value)
    if not 0.0 <= v <= 1.0:
        raise argparse.ArgumentTypeError("value must be in [0, 1]")
    return v


def _non_negative(value: str) -> float:
    v = float(value)
    if v < 0:
        raise argparse.ArgumentTypeError("value must be >= 0")
    return v


def _signed(value: str) -> float:
    v = float(value)
    if not -1.0 <= v <= 1.0:
        raise argparse.ArgumentTypeError("value must be in [-1, 1]")
    return v


def _band(value: str) -> tuple[str, BandShift]:
    try:
        name, rest = value.split("=", 1)
        parts = [float(x) for x in rest.split(",")]
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "use NAME=HUE[,CHROMA[,LIGHTNESS]], e.g. blues=-8,1.2"
        ) from exc
    if name not in BAND_NAMES:
        raise argparse.ArgumentTypeError(f"band must be one of {', '.join(BAND_NAMES)}")
    parts += [0.0, 1.0, 0.0][len(parts) :]
    return name, BandShift(hue=parts[0], chroma=parts[1], lightness=parts[2])


def _tone(value: str) -> tuple[float, float]:
    try:
        hue, amount = (float(x) for x in value.split(":"))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("use HUE:AMOUNT, e.g. 220:0.4") from exc
    if not 0.0 <= amount <= 1.0:
        raise argparse.ArgumentTypeError("amount must be in [0, 1]")
    return hue % 360.0, amount


def _print_json(obj: Any) -> None:
    print(json.dumps(obj, indent=2, default=str))


# ---------------------------------------------------------------------- shared options


def _add_output(p: argparse.ArgumentParser) -> None:
    p.add_argument("--out", required=True, help="output image path or folder")
    p.add_argument("--quality", type=int, default=95, help="JPEG/WebP quality")
    p.add_argument("--suffix", default="_tonecraft", help="filename suffix for folder output")


def _add_mix(p: argparse.ArgumentParser) -> None:
    g = p.add_argument_group("colour mixer")
    g.add_argument("--exposure", type=float, default=0.0, help="exposure in EV")
    g.add_argument("--contrast", type=_signed, default=0.0)
    g.add_argument("--warmth", type=_signed, default=0.0, help="-1 cool .. 1 warm")
    g.add_argument("--tint", type=_signed, default=0.0, help="-1 green .. 1 magenta")
    g.add_argument("--vibrance", type=_signed, default=0.0)
    g.add_argument("--saturation", type=_signed, default=0.0)
    g.add_argument("--skin-protect", type=_unit, default=0.0, help="hold skin colour 0..1")
    g.add_argument(
        "--band",
        type=_band,
        action="append",
        default=[],
        metavar="NAME=HUE[,CHROMA[,LIGHT]]",
        help=f"selective colour shift; bands: {', '.join(BAND_NAMES)}",
    )
    g.add_argument(
        "--shadows", type=_tone, default=None, metavar="HUE:AMOUNT", help="split-tone shadows"
    )
    g.add_argument("--highlights", type=_tone, default=None, metavar="HUE:AMOUNT")
    g.add_argument("--balance", type=_signed, default=0.0, help="split-toning balance")


def _add_look(p: argparse.ArgumentParser, required: bool = False) -> None:
    g = p.add_argument_group("look")
    g.add_argument("--look", choices=list(LOOKS), required=required, help="curated look")
    g.add_argument("--strength", type=_non_negative, default=1.0, help="look strength")
    g.add_argument("--blend", choices=list(LOOKS), default=None, help="second look to blend in")
    g.add_argument("--blend-weight", type=_unit, default=0.5)


def _mix_from_args(args: argparse.Namespace) -> Mix:
    split = SplitTone(
        shadow_hue=args.shadows[0] if args.shadows else 220.0,
        shadow_amount=args.shadows[1] if args.shadows else 0.0,
        highlight_hue=args.highlights[0] if args.highlights else 60.0,
        highlight_amount=args.highlights[1] if args.highlights else 0.0,
        balance=args.balance,
    )
    return Mix(
        exposure=args.exposure,
        contrast=args.contrast,
        warmth=args.warmth,
        tint=args.tint,
        vibrance=args.vibrance,
        saturation=args.saturation,
        skin_protect=args.skin_protect,
        bands=dict(args.band),
        split=split,
    )


def _output_suffix(src: Path) -> str:
    """Keep the source extension, except HEIC/HEIF, which is written as JPEG."""
    return ".jpg" if src.suffix.lower() in HEIF_EXTENSIONS else src.suffix


def _output_path(src: Path, out: Path, many: bool, suffix: str) -> Path:
    if many or out.suffix.lower() not in IMAGE_EXTENSIONS:
        return out / f"{src.stem}{suffix}{_output_suffix(src)}"
    if out.suffix.lower() in HEIF_EXTENSIONS:
        return out.with_suffix(".jpg")
    return out


def _read(path: Path) -> tuple[Any, ImageMetadata]:
    loaded = read_image(path)
    return loaded.image, loaded.metadata


def _batch(args: argparse.Namespace) -> tuple[list[Path], bool]:
    files = list_images(args.input)
    return files, len(files) > 1 or Path(args.input).is_dir()


# ---------------------------------------------------------------------- photo commands


def cmd_auto(args: argparse.Namespace) -> int:
    files, many = _batch(args)
    results = []
    for f in files:
        img, meta = _read(f)
        params, _, report = estimate_calibration(
            downscale(img, ANALYSIS_SIDE),
            strength=args.strength,
            local_contrast=not args.no_local_contrast,
        )
        dst = _output_path(f, Path(args.out), many, args.suffix)
        save_image(dst, Recipe(auto=params).render(img), quality=args.quality, metadata=meta)
        results.append(
            {"input": str(f), "output": str(dst), "report": report, "params": params.to_dict()}
        )
        if not args.json:
            print(f"{f.name} -> {dst}")
            for line in report:
                print(f"  - {line}")
    if args.json:
        _print_json(results)
    return 0


def _recipe_for(img: Any, args: argparse.Namespace, look: str | None) -> Recipe:
    auto = None
    if getattr(args, "auto", False):
        auto, _, _ = estimate_calibration(downscale(img, ANALYSIS_SIDE))
    return Recipe(
        auto=auto,
        look=look,
        look_strength=args.strength,
        blend_look=args.blend,
        blend_weight=args.blend_weight,
        mix=_mix_from_args(args),
    )


def cmd_grade(args: argparse.Namespace) -> int:
    files, many = _batch(args)
    t0 = time.perf_counter()
    for f in files:
        img, meta = _read(f)
        look = args.look
        if look is None:
            base = downscale(img, 512)
            look = recommend_looks(base, top=1)[0].look
        recipe = _recipe_for(img, args, look)
        dst = _output_path(f, Path(args.out), many, args.suffix)
        save_image(dst, recipe.render(img), quality=args.quality, metadata=meta)
        picked = "" if args.look else " (recommended)"
        print(f"{f.name} -> {dst}  [{', '.join(recipe.describe())}]{picked}")
    print(f"{len(files)} photo(s) in {time.perf_counter() - t0:.2f}s")
    return 0


def cmd_mix(args: argparse.Namespace) -> int:
    files, many = _batch(args)
    for f in files:
        img, meta = _read(f)
        recipe = _recipe_for(img, args, args.look)
        dst = _output_path(f, Path(args.out), many, args.suffix)
        save_image(dst, recipe.render(img), quality=args.quality, metadata=meta)
        print(f"{f.name} -> {dst}  [{', '.join(recipe.describe())}]")
    return 0


def cmd_match(args: argparse.Namespace) -> int:
    files, many = _batch(args)
    refs = load_images(args.reference)
    loaded = [_read(f) for f in files]
    photos = [im for im, _ in loaded]
    t0 = time.perf_counter()
    lut = learn_match(photos, refs, protect_skin=args.protect_skin, smoothness=args.smoothness)
    for f, (img, meta) in zip(files, loaded, strict=True):
        auto = estimate_calibration(downscale(img, ANALYSIS_SIDE))[0] if args.auto else None
        basis = apply_calibration(img, auto) if auto is not None else img
        strength = guarded_match_strength(basis, lut, args.strength)
        recipe = Recipe(auto=auto, match=lut, match_strength=strength)
        dst = _output_path(f, Path(args.out), many, args.suffix)
        save_image(dst, recipe.render(img), quality=args.quality, metadata=meta)
        eased = "" if strength >= args.strength - 1e-9 else f"  [match eased to {strength:.2f}]"
        print(f"{f.name} -> {dst}{eased}")
    print(
        f"matched {len(files)} photo(s) to {len(refs)} reference(s) "
        f"in {time.perf_counter() - t0:.2f}s"
    )
    if args.save_lut:
        write_cube(lut, args.save_lut, (f"tonecraft match to {args.reference}",))
        print(f"also wrote {args.save_lut}")
    return 0


def cmd_match_shoot(args: argparse.Namespace) -> int:
    files = list_images(args.input)
    if len(files) < 2 and args.anchor is None:
        raise ValueError("match-shoot needs a folder with at least two photos (or --anchor)")
    loaded = [_read(f) for f in files]
    images = [im for im, _ in loaded]
    anchor_index = None
    anchor_image = None
    if args.anchor:
        names = [f.name for f in files]
        if args.anchor in names:
            anchor_index = names.index(args.anchor)
        else:
            anchor_image = load_image(args.anchor)
    res = harmonize_shoot(
        images,
        anchor_index=anchor_index,
        anchor_image=anchor_image,
        neutral=args.neutral,
        strength=args.strength,
        names=[f.name for f in files],
    )
    out = Path(args.out)
    for f, img, (_, meta) in zip(files, res.images, loaded, strict=True):
        dst = out / f"{f.stem}{args.suffix}{_output_suffix(f)}"
        save_image(dst, img, quality=args.quality, metadata=meta)
    if args.json:
        _print_json(res.to_dict())
    else:
        for line in res.report:
            print(f"  {line}")
        print(f"wrote {len(files)} photo(s) to {out}")
    return 0


def cmd_suggest(args: argparse.Namespace) -> int:
    img: Any = downscale(load_image(args.input), ANALYSIS_SIDE)
    if args.auto:
        img = Recipe(auto=estimate_calibration(img)[0]).render(img)
    analysis = analyze_scene(img)
    recs = recommend_looks(img, top=args.top, analysis=analysis)
    if args.compare:
        from .viewer import make_entry, write_viewer

        entries = [
            make_entry(r.look, img, _look_lut(r.look), description="; ".join(r.reasons))
            for r in recs
        ]
        write_viewer(
            entries, args.compare, title=f"tonecraft suggestions for {Path(args.input).name}"
        )
    if args.json:
        _print_json(
            {"analysis": analysis.to_dict(), "recommendations": [r.to_dict() for r in recs]}
        )
        return 0
    print(
        f"scene: {analysis.mood}; skin {analysis.skin:.0%}; "
        f"key {analysis.key:.2f}; ~{analysis.cast_k:.0f}K"
    )
    for i, r in enumerate(recs, 1):
        print(f"{i}. {r.look:<16} {r.score:5.1f}  {'; '.join(r.reasons)}")
    if args.compare:
        print(f"wrote {args.compare}")
    return 0


def _look_lut(name: str) -> Any:
    from .looks import look_lattice

    return look_lattice(name)


def cmd_looks(args: argparse.Namespace) -> int:
    for name, look in LOOKS.items():
        print(f"  {name:<16} {look.description}")
    return 0


def cmd_palette(args: argparse.Namespace) -> int:
    imgs = load_images(args.input)
    pal = extract_palette(imgs, n_colors=args.colors, seed=args.seed)
    if args.json:
        _print_json(pal.to_dict())
        return 0
    print(f"harmony: {pal.harmony}")
    for c in pal.colors:
        lum, chroma, hue = c.oklch
        bar = "#" * max(1, round(c.weight * 40))
        print(f"  {c.hex}  L={lum:.2f} C={chroma:.3f} h={hue:5.1f}  {100 * c.weight:5.1f}%  {bar}")
    return 0


def cmd_compare(args: argparse.Namespace) -> int:
    from .viewer import make_entry, write_viewer

    looks = args.look or list(LOOKS)
    files = list_images(args.input)
    entries = []
    for f in files:
        img = load_image(f)
        for name in looks:
            label = name if len(files) == 1 else f"{name} / {f.stem}"
            entries.append(
                make_entry(label, img, _look_lut(name), description=LOOKS[name].description)
            )
    out = write_viewer(entries, args.out, title=args.title)
    print(f"wrote {out}")
    return 0


def cmd_studio(args: argparse.Namespace) -> int:  # pragma: no cover - interactive
    from .studio import serve

    serve(args.host, args.port, open_browser=not args.no_browser)
    return 0


def cmd_demo(args: argparse.Namespace) -> int:
    from .demo import run_demo

    summary = run_demo(Path(args.out), quick=args.quick, figures=not args.no_figures)
    print(f"demo written to {args.out}")
    for k, v in summary.items():
        print(f"  {k}: {v}")
    return 0


# ---------------------------------------------------------------------- pro: LUT export


def cmd_export_lut(args: argparse.Namespace) -> int:
    auto = None
    if args.auto_from:
        auto = estimate_calibration(downscale(load_image(args.auto_from), ANALYSIS_SIDE))[0]
    match = None
    if args.reference:
        sources = resolve_source(args.source)
        match = learn_match(sources, load_images(args.reference), protect_skin=args.protect_skin)
    recipe = Recipe(
        auto=auto,
        match=match,
        look=args.look,
        look_strength=args.strength,
        blend_look=args.blend,
        blend_weight=args.blend_weight,
        mix=_mix_from_args(args),
    )
    title = args.title or Path(args.out).stem
    lut = recipe.to_lut(args.size, title=title)
    path = write_cube(lut, args.out, (f"tonecraft {__version__}: {', '.join(recipe.describe())}",))
    report = inspect_lut(lut)
    print(
        f"wrote {path}  [{lut.size}^3; {', '.join(recipe.describe())}]; verdict: {report.verdict}"
    )
    if auto is not None and auto.local_contrast:
        print("  note: local contrast is spatial and is not part of a LUT")
    return 0


def cmd_lut_inspect(args: argparse.Namespace) -> int:
    report = inspect_lut(read_cube(args.lut))
    print(report.to_json() if args.json else report.format_text())
    return 0 if report.verdict != "risky" or not args.strict else 2


def cmd_lut_apply(args: argparse.Namespace) -> int:
    lut = read_cube(args.lut)
    files, many = _batch(args)
    for f in files:
        img, meta = _read(f)
        dst = _output_path(f, Path(args.out), many, args.suffix)
        save_image(
            dst,
            apply_image(lut, img, strength=args.strength, interp=args.interp),
            quality=args.quality,
            metadata=meta,
        )
        print(f"{f.name} -> {dst}")
    return 0


def cmd_lut_blend(args: argparse.Namespace) -> int:
    out = blend(read_cube(args.a), read_cube(args.b), args.weight, title=args.title or "")
    if args.strength is not None:
        out = mix(out, args.strength)
    path = write_cube(out, args.out, (f"blend of {args.a} and {args.b}, weight {args.weight}",))
    print(f"wrote {path}  [{out.size}^3]")
    return 0


def cmd_lut_chain(args: argparse.Namespace) -> int:
    out = compose(read_cube(args.first), read_cube(args.second), size=args.size)
    path = write_cube(out, args.out, (f"chain: {args.second}({args.first}(x))",))
    print(f"wrote {path}  [{out.size}^3]")
    return 0


# ---------------------------------------------------------------------- parser


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="tonecraft",
        description="Auto colour calibration, grading and mixing for photographers.",
    )
    p.add_argument("--version", action="version", version=f"tonecraft {__version__}")
    sub = p.add_subparsers(dest="command", required=True, metavar="COMMAND")

    a = sub.add_parser("auto", help="one-click auto calibration (white balance, exposure, tone)")
    a.add_argument("input", help="photo or folder")
    _add_output(a)
    a.add_argument("--strength", type=float, default=1.0, help="0 = untouched, 1 = full")
    a.add_argument("--no-local-contrast", action="store_true")
    a.add_argument("--json", action="store_true")
    a.set_defaults(func=cmd_auto)

    g = sub.add_parser("grade", help="apply a curated look (recommended one if --look is omitted)")
    g.add_argument("input", help="photo or folder")
    _add_output(g)
    _add_look(g)
    g.add_argument("--auto", action="store_true", help="auto-calibrate first")
    _add_mix(g)
    g.set_defaults(func=cmd_grade)

    m = sub.add_parser("mix", help="selective OKLCh colour mixer, split toning and light controls")
    m.add_argument("input", help="photo or folder")
    _add_output(m)
    m.add_argument("--auto", action="store_true", help="auto-calibrate first")
    _add_mix(m)
    _add_look(m)
    m.set_defaults(func=cmd_mix)

    mt = sub.add_parser("match", help="match the colours of reference photo(s)")
    mt.add_argument("input", help="photo or folder")
    mt.add_argument("--reference", required=True, help="reference photo or folder (moodboard)")
    _add_output(mt)
    mt.add_argument("--strength", type=_non_negative, default=1.0)
    mt.add_argument("--protect-skin", type=_unit, default=0.7)
    mt.add_argument("--smoothness", type=_non_negative, default=0.15)
    mt.add_argument("--auto", action="store_true", help="auto-calibrate first")
    mt.add_argument("--save-lut", default=None, help="also write the learned match as a .cube")
    mt.set_defaults(func=cmd_match)

    ms = sub.add_parser("match-shoot", help="make a whole shoot consistent (WB, exposure, tone)")
    ms.add_argument("input", help="folder of photos")
    _add_output(ms)
    ms.add_argument(
        "--anchor", default=None, help="hero photo (file name in the folder, or a path)"
    )
    ms.add_argument(
        "--neutral", action="store_true", help="also neutralize the shared white balance"
    )
    ms.add_argument("--strength", type=_unit, default=1.0)
    ms.add_argument("--json", action="store_true")
    ms.set_defaults(func=cmd_match_shoot)

    sg = sub.add_parser("suggest", help="analyze a photo and rank the looks that suit it")
    sg.add_argument("input")
    sg.add_argument("--top", type=int, default=3)
    sg.add_argument("--auto", action="store_true", help="analyze the auto-calibrated photo")
    sg.add_argument("--compare", default=None, help="write a before/after HTML of the suggestions")
    sg.add_argument("--json", action="store_true")
    sg.set_defaults(func=cmd_suggest)

    lk = sub.add_parser("looks", help="list the curated looks")
    lk.set_defaults(func=cmd_looks)

    pa = sub.add_parser("palette", help="dominant perceptual palette and harmony of photo(s)")
    pa.add_argument("input")
    pa.add_argument("--colors", type=int, default=6)
    pa.add_argument("--seed", type=int, default=0)
    pa.add_argument("--json", action="store_true")
    pa.set_defaults(func=cmd_palette)

    cp = sub.add_parser("compare", help="offline before/after HTML viewer of looks on photo(s)")
    cp.add_argument("input")
    cp.add_argument("--look", nargs="+", choices=list(LOOKS), default=None)
    cp.add_argument("--out", default="compare.html")
    cp.add_argument("--title", default="before / after")
    cp.set_defaults(func=cmd_compare)

    st = sub.add_parser("studio", help="open the local interactive Color Studio in your browser")
    st.add_argument("--host", default="127.0.0.1")
    st.add_argument("--port", type=int, default=8765)
    st.add_argument("--no-browser", action="store_true")
    st.set_defaults(func=cmd_studio)

    d = sub.add_parser("demo", help="end-to-end demo on built-in scenes (outputs, figures, viewer)")
    d.add_argument("--out", default="tonecraft-demo")
    d.add_argument("--quick", action="store_true", help="smaller images and benchmarks")
    d.add_argument("--no-figures", action="store_true", help="skip the PNG figures")
    d.set_defaults(func=cmd_demo)

    e = sub.add_parser(
        "export-lut", help="pro: bake a grade into a .cube 3D LUT for other software"
    )
    e.add_argument("--out", required=True)
    e.add_argument("--size", type=_lut_size, default=33)
    e.add_argument("--title", default="")
    e.add_argument("--auto-from", default=None, help="include the auto calibration of this photo")
    e.add_argument(
        "--reference", default=None, help="include a match to this reference photo/folder"
    )
    e.add_argument(
        "--source", default="neutral", help="photos the match is learned on, or 'neutral'"
    )
    e.add_argument("--protect-skin", type=_unit, default=0.7)
    _add_look(e)
    _add_mix(e)
    e.set_defaults(func=cmd_export_lut)

    lut = sub.add_parser("lut", help="pro: utilities for existing .cube files")
    lsub = lut.add_subparsers(dest="lut_command", required=True, metavar="ACTION")
    li = lsub.add_parser("inspect", help="audit a .cube for banding, clipping and skin drift")
    li.add_argument("lut")
    li.add_argument("--json", action="store_true")
    li.add_argument("--strict", action="store_true", help="exit 2 when the verdict is risky")
    li.set_defaults(func=cmd_lut_inspect)
    la = lsub.add_parser("apply", help="grade photos with a .cube")
    la.add_argument("lut")
    la.add_argument("input")
    _add_output(la)
    la.add_argument("--strength", type=_non_negative, default=1.0)
    la.add_argument("--interp", choices=["tetrahedral", "trilinear"], default="tetrahedral")
    la.set_defaults(func=cmd_lut_apply)
    lb = lsub.add_parser("blend", help="blend two .cube files")
    lb.add_argument("a")
    lb.add_argument("b")
    lb.add_argument("--weight", type=_unit, default=0.5, help="0 = all a, 1 = all b")
    lb.add_argument("--strength", type=_non_negative, default=None, help="opacity of the result")
    lb.add_argument("--title", default="")
    lb.add_argument("--out", required=True)
    lb.set_defaults(func=cmd_lut_blend)
    lc = lsub.add_parser("chain", help="compose two .cube files: second(first(x))")
    lc.add_argument("first")
    lc.add_argument("second")
    lc.add_argument("--size", type=_lut_size, default=None)
    lc.add_argument("--out", required=True)
    lc.set_defaults(func=cmd_lut_chain)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except (FileNotFoundError, ValueError) as exc:
        print(f"tonecraft: error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
