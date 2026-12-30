# tonecraft

[![CI](https://github.com/Shuvam1024/tonecraft/actions/workflows/ci.yml/badge.svg)](https://github.com/Shuvam1024/tonecraft/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

**Auto colour calibration, grading and mixing for photographers and creatives.**

Point tonecraft at a photo, a folder or a whole shoot. It fixes white balance and exposure in
one click and explains what it changed. It makes every frame of a shoot match, recommends
looks that suit each scene, and lets you fine-tune any colour with a perceptual mixer, all on
your own machine. There's also a local browser **Color Studio** with a before/after wipe.
If you also want the grade in Lightroom, Resolve or Premiere, export it as a `.cube` LUT.

![Auto calibration](docs/assets/auto_calibrate.png)

## What it does

| | Command | What you get |
| --- | --- | --- |
| **Auto-calibrate** | `tonecraft auto` | White balance and colour-cast removal, exposure, highlight roll-off, shadow lift and local contrast, plus an audit such as *"Neutralized a warm cast: ~3339K -> ~5307K"* |
| **Match a shoot** | `tonecraft match-shoot` | Camera auto-WB and exposure drift removed across a folder, matched to a hero photo or to the whole shoot |
| **Suggest looks** | `tonecraft suggest` | Scene analysis (skin, light, mood, palette, harmony) and six curated looks ranked for this photo, with reasons |
| **Grade** | `tonecraft grade` | Apply (or blend) looks; with no `--look`, the top recommendation is used |
| **Mix** | `tonecraft mix` | Selective OKLCh colour mixer (skin, reds ... magentas), warmth, tint, vibrance, contrast, split toning, skin protection |
| **Match a reference** | `tonecraft match` | Make photos take on the colours of a reference photo or moodboard (sliced optimal transport, skin-safe) |
| **Color Studio** | `tonecraft studio` | Local browser app: drop a photo, Auto-Calibrate, browse recommended looks, tweak live, drag the before/after wipe, download JPEG/PNG or `.cube` |
| **Pro export** | `tonecraft export-lut`, `tonecraft lut ...` | Bake any grade into a `.cube` 3D LUT; inspect, apply, blend or chain existing LUTs |

## Results

Every number below is reproducible with `tonecraft demo`. It uses procedural scenes with
known ground truth (single-threaded NumPy on an x86-64 Linux machine).

| Workflow | Result |
| --- | --- |
| Auto calibration, 24 simulated camera errors (tungsten, shade, fluorescent, magenta, -0.8 to +0.5 EV) on 4 scenes | Mean error vs. ground truth **7.8 -> 4.0 dE00 (-49%)**. The ColorChecker scene drops 7.0 -> 2.6 |
| Golden-hour guard | Keeps **81%** of intentional warm light, vs. 66% without the guard |
| Shoot consistency (6-frame shoots with random auto-WB/exposure drift, anchor = frame 1) | Error vs. ground truth **9.3 -> 1.2 dE00** (portrait) and **11.3 -> 1.9 dE00** (landscape). Exposure spread **0.46 -> 0.001 EV** |
| Look recommender | Picks `warm-portra` for the portrait, `crisp-velvia` for the landscape and `night-halation` for the night street |
| Reference match (one teal-and-orange reference) | Colour distance to reference **0.083 -> 0.022 (-74%)**. Skin drift under the strong grade **25.9 -> 12.2 dE00** with skin protection |
| Speed | Look grading ~4.8 MP/s. Studio preview re-render ~0.7 s for the full recipe (auto + look + mix). `.cube` export of a 33^3 look in about 3 s from a reference |

## Real-photo check

The table above is measured on procedural scenes. A separate check on 48 readable real photos
(phone and camera JPEGs, plus TIFF) found that auto calibration is often reasonable on ordinary
casts, food, indoor rooms and overcast scenes, and that it can still harm an intentional mood.

On `main` before the follow-up fixes:

- A deep orange sunset was lifted by +1.5 EV and came out pale.
- A night campfire was estimated near 1650 K, and the flames turned green.
- White fog, snow and ice were darkened toward middle grey, by as much as -1.5 EV.
- A magenta indoor tablecloth stayed magenta, and an underwater frame stayed blue.

`match-shoot` reduced colour and exposure spread on four real sets. On one Half Dome frame,
the golden light on the rock was cooled so the frame would match the rest of the set.

HEIC and HEIF are not supported. JPEG output does not keep the ICC profile or EXIF metadata.
TIFF output drops the ICC profile and writes 16-bit input as 8-bit RGB.

Two follow-up changes keep sunset and firelight colour, and limit how far a high-key scene is
darkened. They are not part of this README's baseline until they are merged.

![Shoot consistency](docs/assets/shoot_consistency.png)

![Look recommender](docs/assets/look_recommender.png)

## Quickstart

```bash
git clone https://github.com/Shuvam1024/tonecraft.git
cd tonecraft
python -m venv .venv && source .venv/bin/activate
pip install -e .            # add ".[dev]" for tests and linters

tonecraft studio            # opens the Color Studio at http://127.0.0.1:8765
tonecraft demo              # every workflow on built-in scenes + figures + viewer.html
```

## CLI

```bash
# one-click auto calibration (file or folder), with an audit of what changed
tonecraft auto IMG_2041.jpg --out fixed.jpg
tonecraft auto shoot/ --out calibrated/ --json

# make a whole shoot consistent: match a hero frame, or neutralize the shared balance
tonecraft match-shoot wedding/ --out matched/ --anchor IMG_0007.jpg
tonecraft match-shoot street/ --out matched/ --neutral

# what looks suit this photo? (optionally write an offline before/after page)
tonecraft suggest portrait.jpg --compare suggestions.html

# grade: recommended look by default, or pick, blend and auto-calibrate first
tonecraft grade portrait.jpg --out graded.jpg
tonecraft grade shoot/ --out graded/ --auto --look moody-cinema --strength 0.8 --blend silver-mono --blend-weight 0.2

# selective colour mixer and split toning
tonecraft mix beach.jpg --out mixed.jpg --band blues=-8,1.2 --band greens=10,0.85 \
  --shadows 220:0.35 --highlights 60:0.25 --vibrance 0.2 --skin-protect 0.6

# match the colours of a reference photo or moodboard folder
tonecraft match my_photo.jpg --reference moodboard/ --out matched.jpg

# pro: export any grade as a .cube 3D LUT, and work with existing LUTs
tonecraft export-lut --look warm-portra --warmth 0.1 --out portra.cube
tonecraft export-lut --reference golden_hour.jpg --size 65 --out golden.cube
tonecraft lut inspect downloaded_look.cube --strict
tonecraft lut apply golden.cube shoot/ --out graded/
```

Curated looks (`tonecraft looks`): `warm-portra`, `clean-editorial`, `moody-cinema`,
`crisp-velvia`, `night-halation`, `silver-mono`.

### Python API

```python
from tonecraft.calibrate import auto_calibrate
from tonecraft.harmonize import harmonize_shoot
from tonecraft.imageio import load_image, save_image
from tonecraft.mixer import Mix
from tonecraft.recipe import Recipe
from tonecraft.scene import recommend_looks

photo = load_image("portrait.jpg")
auto = auto_calibrate(photo)
print("\n".join(auto.report))

best = recommend_looks(auto.image, top=1)[0]
recipe = Recipe(auto=auto.params, look=best.look, mix=Mix(vibrance=0.2).with_band("blues", hue=-8))
save_image("graded.jpg", recipe.render(photo))
recipe.to_lut(33)  # same grade as a 3D LUT (local contrast excluded)
```

## Repository layout

| Path | What's there |
|---|---|
| [`src/tonecraft/`](src/tonecraft) | The library and CLI. Photo workflows: `calibrate.py` (auto), `harmonize.py` (match-shoot), `scene.py` and `looks.py` (suggest), `mixer.py`, `recipe.py` (shared pipeline). Colour engine: `color.py`, `transfer.py`, `fitter.py`, `cube.py`. Apps and outputs: `studio.py`, `studio_ui.py`, `viewer.py`, `demo.py`, `figures.py` |
| [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) | Design reference: workflows, colour math, lattice engine, reference matching and trade-offs |
| [`docs/assets/`](docs/assets) | Figures shown in this README (`tonecraft demo` writes the same figures to its output folder) |
| [`tests/`](tests) | Tests for every workflow, the colour engine, the CLI and the Color Studio |

## How it works

Every command shares one **Recipe** pipeline: **auto calibration -> local contrast ->
reference match -> look (+ blend) -> colour mix**. Everything except local contrast is a
per-pixel colour function. It is baked into a lattice once and applied with tetrahedral
interpolation, so a preview, a 40 MP original and a `.cube` export all get the same grade.

- **Auto calibration**: Shades-of-Gray plus neutral-highlight illuminant estimation, with
  two guards. The golden-hour guard uses the mired gap between highlight and shadow light,
  and the skin guard keeps coherent skin regions inside the skin locus. Exposure is
  zone-anchored and adapts to low-key scenes. Tone gets a soft highlight shoulder, an OKLab
  shadow lift, halo-limited local contrast and skin-aware vibrance.
- **Shoot consistency**: per-photo illuminant, exposure anchor, OKLab tone quantiles and
  chroma are measured. Each photo gets WB gains, EV, a monotone tone curve and a chroma
  scale toward an anchor or consensus target, refined in a closed loop.
- **Recommender**: interpretable scene features and per-look affinities, minus a measured
  skin-drift penalty. Every suggestion explains itself.
- **Colour engine**: OKLab/OKLCh and CIEDE2000 throughout. Reference matching uses
  iterative sliced optimal transport fitted to a Laplacian-regularized lattice with a
  monotonic grey axis.

The full design, including module boundaries, colour math and trade-offs, is in
[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

### Looks and the colour engine

![Looks](docs/assets/before_after_grades.png)

![Diagnostics](docs/assets/lut_diagnostics_dashboard.png)

![Interpolation and fitting benchmark](docs/assets/interpolation_and_fit_benchmark.png)

## Development

```bash
pip install -e ".[dev]"
ruff check . && ruff format --check . && mypy src
pytest                       # full suite
pytest -m "not slow"         # skip the figure-rendering test
```

CI runs lint, type-checking and the test suite on Python 3.11 and 3.12. It also runs an
end-to-end `tonecraft demo` and a Color Studio smoke test, and uploads the outputs as an
artifact.

## License

[MIT](LICENSE)
