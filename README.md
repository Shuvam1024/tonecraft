# tonecraft

[![CI](https://github.com/Shuvam1024/tonecraft/actions/workflows/ci.yml/badge.svg)](https://github.com/Shuvam1024/tonecraft/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

**Turn any reference photo into a smooth, skin-tone-safe 3D LUT (`.cube`) you can drop into Lightroom, Photoshop, Capture One, DaVinci Resolve or Premiere.**

tonecraft learns a colour grade from one photo (or a moodboard), transfers it in the perceptual
OKLab colour space with iterative sliced optimal transport, fits it to a regularized 3D lattice so it
never bands or posterizes, and bakes it into a standard `.cube` file. It also audits any LUT for banding,
clipping and skin-tone drift, extracts palettes, blends and chains LUTs, and ships four film-inspired looks.

![Before/after grades](docs/assets/before_after_grades.png)

## Why

Colour-transfer tricks (histogram matching, Reinhard mean/std transfer) produce muddy greys, posterized
gradients and orange or green faces. LUTs made by hand take hours. tonecraft treats look transfer as a
measurable optimization problem:

- **Perceptual transport.** Colours are matched in OKLab with iterative sliced optimal transport, so the
  grade moves the whole colour *distribution* rather than one channel at a time.
- **Skin-tone protection.** A soft skin-locus weight (Fitzpatrick I–VI) holds faces near their original hue
  and lightness while the rest of the image takes the look.
- **Smooth by construction.** The lattice is fitted with a Laplacian smoothness prior and a monotonic
  neutral axis, so gradients like skies stay clean and greys stay grey.
- **Honest diagnostics.** Every LUT gets a health report: banding risk, curvature, gamut clipping, gray-axis
  tint and reversals, and CIEDE2000 drift on ColorChecker and skin patches.

## Results

All numbers come from `tonecraft demo` / `tonecraft.viz.make_all_figures()` on the built-in procedural
scenes (single-threaded NumPy, measured on an x86-64 Linux machine) and are reproducible on any machine.

| What | Result |
| --- | --- |
| Look transfer (one teal-and-orange reference) | colour distance to the reference (sliced Wasserstein, OKLab) **0.083 → 0.022 (−74%)** |
| Skin-tone protection (12 Fitzpatrick I–VI patches, lit and shaded) | mean CIEDE2000 skin drift **25.9 → 12.2 (−53%)** under the same strong grade |
| Laplacian regularization (default `--smoothness 0.15`) | lattice curvature **71.4 → 2.8 (25× smoother)**, banding risk **100 → 0**, while fit error stays flat (RMSE 0.038 → 0.037) |
| Tetrahedral vs trilinear interpolation (17³ LUT, neutral ramp) | mean ΔE00 vs the analytic look **0.050 vs 0.337 (6.7× lower)**, and **zero** colour tint on greys |
| Grading throughput | **4.3 MP/s** tetrahedral, 3.0 MP/s trilinear (one thread, pure NumPy) |
| End-to-end extraction (reference → `.cube`) | **3.2 s** (17³), **3.6 s** (33³), **3.5 s** (65³) |

![LUT diagnostics dashboard](docs/assets/lut_diagnostics_dashboard.png)

![Interpolation and fitting benchmark](docs/assets/interpolation_and_fit_benchmark.png)

## Quickstart

```bash
git clone https://github.com/Shuvam1024/tonecraft.git
cd tonecraft
python -m venv .venv && source .venv/bin/activate
pip install -e .            # add ".[dev]" for tests and linters, ".[neural]" for the PyTorch fitter

tonecraft demo               # scenes, an extracted look, 4 presets, reports, figures and viewer.html
```

Open `tonecraft-demo/viewer.html` for an offline before/after split-slider over every look, with
each LUT's health report beside it.

## CLI

```bash
# learn a look from a reference photo (or a folder of them) and bake a 33^3 .cube
tonecraft extract --reference golden_hour.jpg --out golden.cube

# match your own photos to the reference rather than a neutral calibration set
tonecraft extract --reference moodboard/ --source my_shoot/ --out mood.cube --protect-skin 0.8

# grade one photo or a whole folder (tetrahedral interpolation by default)
tonecraft apply --lut golden.cube --input my_shoot/ --out graded/ --strength 0.8

# audit any .cube (yours or downloaded); --strict exits 2 when the verdict is "risky"
tonecraft inspect golden.cube
tonecraft inspect some_downloaded_look.cube --json --strict

# blend two looks, or chain them: second(first(x))
tonecraft blend golden.cube mood.cube --weight 0.3 --out blend.cube
tonecraft chain golden.cube silver.cube --out golden_then_mono.cube

# dominant perceptual palette and colour harmony
tonecraft palette golden_hour.jpg --colors 6

# built-in film-inspired looks
tonecraft preset --list
tonecraft preset warm-portra --size 65 --out portra.cube

# interactive before/after HTML for any LUTs on any photos
tonecraft preview --lut golden.cube portra.cube --input my_shoot/ --out preview.html
```

| Command | What it does |
| --- | --- |
| `extract` | Reference photo(s) → regularized, skin-safe `.cube` (`--size`, `--smoothness`, `--protect-skin`, `--luma`, `--chroma`, `--method lattice\|rbf\|neural`) |
| `apply` | Grade images or folders with a LUT (`--strength`, `--interp`, `--quality`) |
| `inspect` | LUT health report: banding risk, curvature, clipping, gray-axis tint/reversals, skin and ColorChecker ΔE00 |
| `blend` / `chain` | LUT algebra: weighted blend, opacity, composition |
| `palette` | Weighted OKLCh palette and harmony classification |
| `preset` | `warm-portra`, `night-halation`, `crisp-velvia`, `silver-mono` |
| `preview` | Self-contained before/after split-slider viewer |
| `demo` | The full pipeline end to end (`--quick`, `--no-figures`) |

### Python API

```python
from tonecraft.cube import apply_image, write_cube
from tonecraft.imageio import load_image
from tonecraft.inspect import inspect_lut
from tonecraft.pipeline import ExtractOptions, extract_lut

ref = load_image("golden_hour.jpg")
result = extract_lut(None, [ref], ExtractOptions(size=33, protect_skin=0.7))
write_cube(result.lut, "golden.cube")
print(inspect_lut(result.lut).format_text())
graded = apply_image(result.lut, load_image("portrait.jpg"), strength=0.8)
```

## How it works

```
reference photo(s) ─┐
                    ├─► OKLab samples ─► iterative sliced OT (skin-weighted) ─► colour pairs
source / neutral ───┘                                                           │
                                                                                ▼
        .cube ◄── soft gamut map ◄── monotonic gray axis ◄── Laplacian-regularized lattice fit
          │
          ├─► apply (tetrahedral / trilinear)     ├─► inspect (banding, clipping, ΔE00)
          └─► blend / chain / preview viewer      └─► palette / harmony
```

The colour math, `.cube` grammar, fitting objective, module boundaries and trade-offs are documented in
[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

| Module | Responsibility |
| --- | --- |
| `color.py` | sRGB, linear RGB, OKLab/OKLCh, XYZ, CIELAB, CIEDE2000, skin and ColorChecker targets |
| `cube.py` | `.cube` parser/writer, tetrahedral and trilinear interpolation, LUT algebra |
| `transfer.py` | Iterative sliced optimal transport in OKLab with skin protection |
| `fitter.py` | Laplacian-regularized lattice, RBF and optional neural LUT fitters |
| `pipeline.py` | `extract_lut` end to end |
| `inspect.py` / `palette.py` | LUT health reports, split-toning, palettes |
| `presets.py` | Film-inspired looks defined in OKLCh |
| `viewer.py` / `viz.py` / `demo.py` / `cli.py` | Viewer, figures and benchmarks, demo, command line |

## Development

```bash
pip install -e ".[dev]"
ruff check . && ruff format --check . && mypy src
pytest                       # full suite
pytest -m "not slow"         # skip the figure-rendering test
```

CI runs lint, type-checking and the test suite on Python 3.11 and 3.12, plus an end-to-end
`tonecraft demo` job that uploads the interactive viewer, LUTs, reports and figures as an artifact.

## License

[MIT](LICENSE)
