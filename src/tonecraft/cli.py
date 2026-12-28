"""The ``tonecraft`` command-line interface."""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from . import __version__
from .cube import apply_image, blend, compose, mix, read_cube, write_cube
from .imageio import IMAGE_EXTENSIONS, list_images, load_image, save_image
from .inspect import inspect_lut
from .palette import extract_palette
from .pipeline import ExtractOptions, extract_lut, load_images, resolve_source
from .presets import PRESET_DESCRIPTIONS, PRESETS, preset_lut


def _positive_size(value: str) -> int:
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


def _print_json(obj: Any) -> None:
    print(json.dumps(obj, indent=2))


# ---------------------------------------------------------------------- commands


def cmd_extract(args: argparse.Namespace) -> int:
    sources = None if args.source.lower() == "neutral" else resolve_source(args.source)
    refs = load_images(args.reference)
    opts = ExtractOptions(
        size=args.size,
        smoothness=args.smoothness,
        protect_skin=args.protect_skin,
        luma_strength=args.luma,
        chroma_strength=args.chroma,
        iterations=args.iterations,
        method=args.method,
        seed=args.seed,
        title=args.title or Path(args.out).stem,
    )
    res = extract_lut(sources, refs, opts)
    comments = (
        f"tonecraft {__version__} extract",
        f"reference: {args.reference} ({res.n_reference_images} image(s))",
        f"source: {args.source}; protect_skin={opts.protect_skin}; smoothness={opts.smoothness}",
    )
    out = write_cube(res.lut, args.out, comments)
    report = inspect_lut(res.lut)
    if args.json:
        _print_json({"lut": str(out), "extraction": res.summary(), "inspection": report.to_dict()})
        return 0
    s = res.summary()
    print(f"wrote {out}  [{res.lut.size}^3, {s['method']}]")
    print(
        f"  colour distance to reference (sliced W2): {s['swd_before']:.4f} -> {s['swd_after']:.4f}"
    )
    print(f"  fit RMSE {s['fit_rmse']:.4f} in {s['fit_seconds']:.2f}s; verdict: {report.verdict}")
    print(f"  skin dE00 mean {report.skin_de_mean:.2f}, banding risk {report.banding_risk:.1f}/100")
    for note in res.notes:
        print(f"  note: {note}")
    return 0


def _output_path(src: Path, out: Path, many: bool, suffix: str) -> Path:
    if many or out.suffix.lower() not in IMAGE_EXTENSIONS:
        return out / f"{src.stem}{suffix}{src.suffix}"
    return out


def cmd_apply(args: argparse.Namespace) -> int:
    lut = read_cube(args.lut)
    files = list_images(args.input)
    out = Path(args.out)
    many = len(files) > 1 or Path(args.input).is_dir()
    t0 = time.perf_counter()
    pixels = 0
    for f in files:
        img = load_image(f)
        graded = apply_image(lut, img, strength=args.strength, interp=args.interp)
        dst = _output_path(f, out, many, args.suffix)
        save_image(dst, graded, quality=args.quality)
        pixels += img.shape[0] * img.shape[1]
        print(f"graded {f} -> {dst}")
    dt = time.perf_counter() - t0
    print(f"{len(files)} image(s), {pixels / 1e6:.1f} MP in {dt:.2f}s ({args.interp})")
    return 0


def cmd_inspect(args: argparse.Namespace) -> int:
    report = inspect_lut(read_cube(args.lut))
    if args.json:
        print(report.to_json())
    else:
        print(report.format_text())
    return 0 if report.verdict != "risky" or not args.strict else 2


def cmd_blend(args: argparse.Namespace) -> int:
    a, b = read_cube(args.a), read_cube(args.b)
    out = blend(a, b, args.weight, title=args.title or "")
    if args.strength is not None:
        out = mix(out, args.strength)
    path = write_cube(out, args.out, (f"blend of {args.a} and {args.b}, weight {args.weight}",))
    print(f"wrote {path}  [{out.size}^3]")
    return 0


def cmd_chain(args: argparse.Namespace) -> int:
    first, second = read_cube(args.first), read_cube(args.second)
    out = compose(first, second, size=args.size)
    path = write_cube(out, args.out, (f"chain: {args.second}({args.first}(x))",))
    print(f"wrote {path}  [{out.size}^3]")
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


def cmd_preset(args: argparse.Namespace) -> int:
    if args.list or not args.name:
        for name, desc in PRESET_DESCRIPTIONS.items():
            print(f"  {name:<16} {desc}")
        return 0
    lut = preset_lut(args.name, args.size)
    out = args.out or f"{args.name}.cube"
    path = write_cube(
        lut, out, (f"tonecraft preset {args.name}: {PRESET_DESCRIPTIONS[args.name]}",)
    )
    print(f"wrote {path}  [{lut.size}^3]")
    return 0


def cmd_preview(args: argparse.Namespace) -> int:
    from .viewer import make_entry, write_viewer

    luts = [read_cube(p) for p in args.lut]
    entries = []
    for f in list_images(args.input):
        img = load_image(f)
        for path, lut in zip(args.lut, luts, strict=True):
            name = lut.title or Path(path).stem
            label = name if len(list_images(args.input)) == 1 else f"{name} / {f.stem}"
            entries.append(
                make_entry(label, img, lut, description=f"{Path(path).name} on {f.name}")
            )
    out = write_viewer(entries, args.out, title=args.title)
    print(f"wrote {out}")
    return 0


def cmd_demo(args: argparse.Namespace) -> int:
    from .demo import run_demo

    summary = run_demo(Path(args.out), quick=args.quick, figures=not args.no_figures)
    print(f"demo written to {args.out}")
    for k, v in summary.items():
        print(f"  {k}: {v}")
    return 0


# ---------------------------------------------------------------------- parser


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="tonecraft",
        description=(
            "Perceptual reference-look transfer and 3D LUT (.cube) engine for photographers."
        ),
    )
    p.add_argument("--version", action="version", version=f"tonecraft {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    e = sub.add_parser("extract", help="learn a look from reference photo(s) and bake a .cube LUT")
    e.add_argument("--source", default="neutral", help="photo/folder to grade, or 'neutral'")
    e.add_argument("--reference", required=True, help="reference photo or moodboard folder")
    e.add_argument("--out", required=True, help="output .cube path")
    e.add_argument("--size", type=_positive_size, default=33, help="lattice size (17/33/65)")
    e.add_argument("--protect-skin", type=_unit, default=0.7, help="skin-tone protection 0..1")
    e.add_argument("--smoothness", type=_non_negative, default=0.15, help="lattice smoothing")
    e.add_argument("--luma", type=_non_negative, default=1.0, help="lightness transfer strength")
    e.add_argument("--chroma", type=_non_negative, default=1.0, help="colour transfer strength")
    e.add_argument("--iterations", type=int, default=24, help="sliced OT iterations")
    e.add_argument("--method", choices=["lattice", "rbf", "neural"], default="lattice")
    e.add_argument("--seed", type=int, default=0)
    e.add_argument("--title", default="", help="TITLE written into the .cube file")
    e.add_argument("--json", action="store_true", help="print a JSON summary")
    e.set_defaults(func=cmd_extract)

    a = sub.add_parser("apply", help="grade photos with a .cube LUT")
    a.add_argument("--lut", required=True)
    a.add_argument("--input", required=True, help="image or folder")
    a.add_argument("--out", required=True, help="output image path or folder")
    a.add_argument("--strength", type=_non_negative, default=1.0)
    a.add_argument("--interp", choices=["tetrahedral", "trilinear"], default="tetrahedral")
    a.add_argument("--quality", type=int, default=95, help="JPEG/WebP quality")
    a.add_argument("--suffix", default="_graded", help="filename suffix for folder output")
    a.set_defaults(func=cmd_apply)

    i = sub.add_parser("inspect", help="audit a .cube LUT for banding, clipping and skin drift")
    i.add_argument("lut")
    i.add_argument("--json", action="store_true")
    i.add_argument("--strict", action="store_true", help="exit 2 when the verdict is risky")
    i.set_defaults(func=cmd_inspect)

    b = sub.add_parser("blend", help="blend two LUTs")
    b.add_argument("a")
    b.add_argument("b")
    b.add_argument("--weight", type=_unit, default=0.5, help="0 = all a, 1 = all b")
    b.add_argument("--strength", type=_non_negative, default=None, help="opacity of the result")
    b.add_argument("--title", default="")
    b.add_argument("--out", required=True)
    b.set_defaults(func=cmd_blend)

    c = sub.add_parser("chain", help="compose two LUTs: second(first(x))")
    c.add_argument("first")
    c.add_argument("second")
    c.add_argument("--size", type=_positive_size, default=None)
    c.add_argument("--out", required=True)
    c.set_defaults(func=cmd_chain)

    pa = sub.add_parser("palette", help="dominant perceptual palette and harmony of photo(s)")
    pa.add_argument("input")
    pa.add_argument("--colors", type=int, default=6)
    pa.add_argument("--seed", type=int, default=0)
    pa.add_argument("--json", action="store_true")
    pa.set_defaults(func=cmd_palette)

    pr = sub.add_parser("preset", help="write a built-in film-inspired look as a .cube")
    pr.add_argument("name", nargs="?", choices=list(PRESETS))
    pr.add_argument("--out", default=None)
    pr.add_argument("--size", type=_positive_size, default=33)
    pr.add_argument("--list", action="store_true")
    pr.set_defaults(func=cmd_preset)

    pv = sub.add_parser("preview", help="interactive before/after HTML for LUT(s) on photo(s)")
    pv.add_argument("--lut", required=True, nargs="+")
    pv.add_argument("--input", required=True)
    pv.add_argument("--out", default="preview.html")
    pv.add_argument("--title", default="before / after")
    pv.set_defaults(func=cmd_preview)

    d = sub.add_parser(
        "demo", help="end-to-end demo: extraction, grading, reports, figures, viewer"
    )
    d.add_argument("--out", default="tonecraft-demo")
    d.add_argument("--quick", action="store_true", help="smaller images and benchmarks")
    d.add_argument("--no-figures", action="store_true", help="skip the PNG figures")
    d.set_defaults(func=cmd_demo)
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
