# tonecraft architecture

tonecraft turns a reference photo (or a moodboard folder of them) into a smooth,
skin-tone-safe 3D color transform and bakes it into an Adobe/Iridas `.cube` 3D LUT that
Lightroom, Photoshop, Capture One, DaVinci Resolve, Affinity Photo and OBS can load directly.
It also audits any `.cube` file, so a photographer can check a downloaded LUT pack for
banding, clipping and skin-tone damage before using it on a client's portraits.

This document is the design reference. It was written before the code and is kept in sync
with it.

## 1. Goals and non-goals

**Goals**

1. *Look transfer that photographers can actually use.* The output is a portable `.cube`
   file, not a one-off processed JPEG. A LUT can be applied to a whole shoot, stacked with
   other edits and shared.
2. *Perceptual correctness.* All statistics and distances are computed in OKLab / OKLCh and
   CIELAB, never in gamma-encoded RGB. Colour accuracy is quantified with CIEDE2000.
3. *Artifact-free by construction.* The fitted lattice is regularized (3D Laplacian
   smoothness) and its neutral axis is forced to be monotonic, so baked LUTs do not band,
   posterize or invert tones.
4. *Skin-tone safety.* Strong creative grades (teal-and-orange, green shadows) must not turn
   faces sickly. Skin protection is a first-class, measurable feature.
5. *Fast, dependency-light, offline.* NumPy + SciPy + Pillow + Matplotlib. Optional PyTorch
   only for the neural lattice optimizer. No network access, no model downloads.
6. *Reproducible.* Every stochastic step takes a seed; demo images are generated
   procedurally so every figure in the README can be regenerated bit-for-bit.

**Non-goals**

- Raw decoding and camera profiling (use darktable / RawTherapee / Lightroom first, then
  grade the rendered image with a LUT).
- Spatially varying (local) adjustments. A 3D LUT is a global per-pixel colour map by
  definition; masks and dodging belong in the editor.
- 1D-only LUTs and `.3dl` / `.csp` formats (possible future work, see section 10).

## 2. System overview

```mermaid
flowchart LR
    subgraph Inputs
        SRC[Source photo(s)<br/>or neutral calibration set]
        REF[Reference photo<br/>or moodboard folder]
        CUBEIN[Third-party .cube]
    end

    subgraph Core["Perceptual colour core (color.py)"]
        CS[sRGB / linear / XYZ / CIELAB<br/>LMS / OKLab / OKLCh]
        DE[CIEDE2000]
        TGT[ColorChecker 24 + Fitzpatrick I-VI skin set]
    end

    subgraph Learn["Look learning"]
        SOT[Iterative sliced OT<br/>transfer.py]
        SKIN[Skin-tone protection mask]
        FIT[Regularized lattice fitter<br/>fitter.py: lattice / rbf / neural]
    end

    subgraph LUT["3D LUT engine (cube.py)"]
        IO[.cube parse / write]
        INT[Trilinear + tetrahedral<br/>interpolation]
        OPS[Mix / blend / compose / resample]
    end

    subgraph Audit["Diagnostics"]
        INS[inspect.py<br/>banding, monotonicity, clipping,<br/>dE00 ColorChecker / skin, split toning]
        PAL[palette.py<br/>OKLab k-means + harmony]
    end

    subgraph Out["Outputs"]
        CUBE[look.cube]
        IMG[Graded photos]
        HTML[Before/after HTML viewer]
        FIG[PNG figures]
    end

    SRC --> SOT
    REF --> SOT
    CS --> SOT
    SOT --> SKIN --> FIT --> IO --> CUBE
    CUBEIN --> IO
    IO --> INT --> IMG
    IO --> OPS --> IO
    IO --> INS
    TGT --> INS
    DE --> INS
    REF --> PAL
    INS --> HTML
    INT --> HTML
    INS --> FIG
```

### Module boundaries

| Module | Responsibility | Depends on |
| --- | --- | --- |
| `color.py` | Colour-space transforms, CIEDE2000, reference targets (ColorChecker, skin set), skin-locus weights | NumPy |
| `cube.py` | `Lut3D` data model, `.cube` I/O and validation, trilinear/tetrahedral interpolation, LUT algebra | NumPy |
| `transfer.py` | Pixel sampling, iterative sliced optimal transport in OKLab, skin protection, strength controls | `color` |
| `fitter.py` | Scattered colour pairs to lattice: sparse Laplacian-regularized least squares, thin-plate RBF, optional PyTorch neural lattice; neutral-axis monotonic projection | `color`, `cube`, SciPy, (torch) |
| `pipeline.py` | `extract_lut` orchestration used by CLI and Python API | `transfer`, `fitter`, `imageio`, `samples` |
| `inspect.py` | LUT health report: smoothness, banding risk, monotonicity, clipping, ColorChecker / skin dE00, tone curve, split toning | `color`, `cube` |
| `palette.py` | Dominant palette by k-means in OKLab, harmony classification | `color` |
| `presets.py` | Four film-inspired looks defined analytically in OKLab and baked to `Lut3D` | `color`, `cube` |
| `samples.py` | Procedural photographic test scenes (portrait, ColorChecker card, landscape, neon street) | `color` |
| `imageio.py` | Load/save 8- and 16-bit images as float32 RGB, folder iteration | Pillow |
| `viz.py` | Publication figures (Matplotlib, Agg backend) | everything above |
| `viewer.py` | Self-contained interactive before/after HTML viewer | `imageio`, `inspect` |
| `cli.py` | `tonecraft` command (argparse) | everything above |

Rules: `color` and `cube` are pure NumPy and know nothing about files on disk or images;
only `imageio`, `viewer`, `viz` and `cli` touch the filesystem. Matplotlib is imported
lazily inside `viz` so the core can be used in headless services without it.

## 3. Colour science core

All transforms are vectorized over arrays of shape `(..., 3)` and work in float64 by
default (float32 input is upcast internally and returned as float64 unless noted).

### 3.1 sRGB transfer function

$$
C_{lin} = \begin{cases} C / 12.92 & C \le 0.04045 \\ \left(\frac{C + 0.055}{1.055}\right)^{2.4} & C > 0.04045 \end{cases}
\qquad
C = \begin{cases} 12.92\,C_{lin} & C_{lin} \le 0.0031308 \\ 1.055\,C_{lin}^{1/2.4} - 0.055 & \text{otherwise} \end{cases}
$$

Negative values are handled with a sign-preserving extension so out-of-gamut intermediates
from optimal transport round-trip without NaNs.

### 3.2 OKLab (Ottosson 2020)

$$
\begin{bmatrix} l \\ m \\ s \end{bmatrix} = M_1 \begin{bmatrix} R \\ G \\ B \end{bmatrix}_{lin},
\quad (l', m', s') = \sqrt[3]{(l, m, s)},
\quad \begin{bmatrix} L \\ a \\ b \end{bmatrix} = M_2 \begin{bmatrix} l' \\ m' \\ s' \end{bmatrix}
$$

with the published linear-sRGB matrices `M1` and `M2`. The inverse uses the exact inverse
matrices and cubing. OKLCh is the polar form: $C = \sqrt{a^2 + b^2}$,
$h = \operatorname{atan2}(b, a)$.

OKLab is used for transport and statistics because it is close to perceptually uniform,
has good hue linearity (blue does not drift to purple as chroma changes, unlike CIELAB), and
is cheap: two 3x3 matrices and a cube root.

### 3.3 CIE XYZ, CIELAB and CIEDE2000

Linear sRGB to XYZ uses the IEC 61966-2-1 D65 matrix, CIELAB uses the D65 reference white
with the standard $\epsilon = 216/24389$, $\kappa = 24389/27$ piecewise function.

CIEDE2000 follows Sharma, Wu and Dalal, *The CIEDE2000 color-difference formula:
Implementation notes, supplementary test data, and mathematical observations* (Color
Research & Application, 2005), including the hue-angle edge cases (mean hue when
$|h_1 - h_2| > 180°$, zero-chroma handling). The test suite checks all 34 published test
pairs to four decimals, plus symmetry.

### 3.4 Reference targets

- **ColorChecker 24**: the X-Rite / Macbeth patches in sRGB (D65) as published by X-Rite.
  Used to measure how far a LUT moves well-known reference colours (mean and max dE00).
- **Skin set**: representative lit and shaded patches for Fitzpatrick types I-VI (12
  patches). These are representative rendered sRGB values for auditing, not clinical
  measurements.

### 3.5 Skin-tone locus weight

A smooth weight $w(x) \in [0, 1]$ in OKLab:

$$
w = \exp\left(-\tfrac{1}{2} (\mathbf{c} - \mu)^\top \Sigma^{-1} (\mathbf{c} - \mu)\right) \cdot g(L)
$$

where $\mathbf{c} = (a, b)$, $\mu$ and $\Sigma$ are the mean and (inflated) covariance of the
skin set's chromaticities, and $g(L)$ is a soft lightness gate (logistic ramps at
$L \approx 0.2$ and $L \approx 0.97$) so near-black and specular highlights are not
treated as skin. Being a Gaussian, the mask has no hard edges, which matters: any
discontinuity in the mask becomes a discontinuity in the LUT.

## 4. 3D LUT engine

### 4.1 Data model

`Lut3D(table, title, domain_min, domain_max)` where `table` has shape `(N, N, N, 3)`
indexed `table[r, g, b]`. The `.cube` file stores rows with **red changing fastest**,
then green, then blue; the parser reshapes to `(b, g, r, 3)` and transposes.

### 4.2 `.cube` grammar (Adobe Cube LUT Specification 1.0)

- `TITLE "text"` (optional), `LUT_3D_SIZE N` (2 <= N <= 256),
  `DOMAIN_MIN r g b`, `DOMAIN_MAX r g b` (optional, default 0 and 1),
  `#` comments and blank lines anywhere, then exactly $N^3$ data rows of three floats.
- Strict validation: wrong row count, non-numeric or non-finite values, wrong arity,
  `DOMAIN_MIN >= DOMAIN_MAX`, duplicate keywords and `LUT_1D_SIZE` (1D LUTs are not
  supported) raise `CubeFormatError` with the offending line number.
- Writer emits a comment header, `TITLE`, `LUT_3D_SIZE`, domain lines and rows with
  6 decimals, which round-trips at better than 1e-6.

### 4.3 Interpolation

Input $x$ is mapped to lattice coordinates $u = (x - d_{min}) / (d_{max} - d_{min}) \cdot (N-1)$,
clipped, split into base index $i = \lfloor u \rfloor$ (capped at $N-2$) and fraction
$f = u - i$.

**Trilinear** blends all 8 corners of the cell.

**Tetrahedral** splits the cube into 6 tetrahedra that all share the main diagonal
$c_{000} \to c_{111}$, picks one by the ordering of $(f_r, f_g, f_b)$ and blends 4 vertices.
For $f_r \ge f_g \ge f_b$:

$$
y = c_{000} + f_r (c_{100} - c_{000}) + f_g (c_{110} - c_{100}) + f_b (c_{111} - c_{110})
$$

and the other five orderings are permutations. Why it matters for photographers: for a
neutral input ($f_r = f_g = f_b$) tetrahedral interpolation touches **only** the diagonal
nodes, so grays are interpolated purely from gray nodes. Trilinear mixes in off-diagonal
nodes, so a LUT that saturates colours leaks tint into gray ramps. tonecraft implements both
fully vectorized (masks over the 6 cases, no Python loops) and benchmarks them in
`docs/assets/interpolation_and_fit_benchmark.png`.

### 4.4 LUT algebra

- `identity(N)`; `mix(lut, s) = (1 - s) I + s L` (opacity, applied to the table, which is
  exact because both interpolators are linear in the node values);
- `blend(a, b, w)` resamples `b` to `a`'s size when needed;
- `compose(a, b)` = `b(a(x))`, evaluated by pushing `a`'s nodes through `b` with
  tetrahedral interpolation;
- `resample(lut, N)` and `normalize_domain(lut)` (rebake a non-unit domain onto [0, 1]).

## 5. Look learning

### 5.1 Pipeline

```mermaid
sequenceDiagram
    participant U as User / CLI
    participant P as pipeline.extract_lut
    participant T as transfer
    participant F as fitter
    participant C as cube
    U->>P: source(s) or "neutral", reference(s), options
    P->>T: sample pixels (stratified, seeded)
    T->>T: sRGB -> OKLab
    T->>T: iterative sliced OT (K random rotations)
    T->>T: luma / chroma strength + skin protection
    T-->>P: pairs (x_i in RGB, y_i in RGB)
    P->>F: fit lattice (size N, smoothness lambda)
    F->>F: sparse solve (W^T W + lambda L^T L + mu I) d = W^T r
    F->>F: neutral-axis isotonic projection, clip to [0, 1]
    F-->>P: Lut3D
    P->>C: write .cube
    P-->>U: Lut3D + ExtractionReport
```

### 5.2 Iterative sliced optimal transport (IDT)

Following Pitié, Kokaram and Dahyot (2005/2007) and Rabin et al. (sliced Wasserstein), with
source samples $X \in \mathbb{R}^{n \times 3}$ and reference samples $Y \in \mathbb{R}^{m \times 3}$
in OKLab:

1. Draw a random orthonormal basis $R_k$ (QR of a Gaussian matrix, seeded).
2. Project: $X R_k$, $Y R_k$.
3. For each of the 3 axes solve 1D optimal transport exactly by quantile matching:
   $t_j(p) = F^{-1}_{Y,j}(F_{X,j}(p))$, computed by sorting and `np.interp` over quantiles
   (works for $n \ne m$).
4. Move: $X \leftarrow X + \eta\,(t(XR_k) - XR_k) R_k^\top$ with relaxation $\eta \le 1$.

After $K$ iterations (default 24) the joint 3D distribution of $X$ matches $Y$ in sliced
Wasserstein distance. Cost is $O(K (n \log n + m \log m))$; with $n, m \le 60\,000$ samples this
runs in well under a second. The sliced Wasserstein distance before and after is reported.

Multiple reference photos (a moodboard) are pooled with an equal number of samples per
image, so one huge image does not dominate.

### 5.3 Strength controls and skin protection

With displacement $\delta = X_{OT} - X$ split into lightness $\delta_L$ and chroma
$\delta_{ab}$:

$$
y = x + (1 - p\,w(x)) \odot (\alpha_L \delta_L,\ \alpha_C \delta_{ab})
$$

where $\alpha_L, \alpha_C$ are luminance and chroma transport strengths, $p \in [0, 1]$ is
`--protect-skin` and $w$ the skin weight of the **source** colour (section 3.5). Protection
is applied to the displacement field, not as a post-hoc image mask, so the result is still a
pure colour-to-colour function and can be baked into a LUT.

### 5.4 Source: photo or neutral calibration set

`--source <img>` learns "make *this* photo look like the reference". That map is only
constrained on colours present in the source; the regularizer fills the rest.
`--source neutral` uses a built-in calibration set made of the procedural scenes from
`samples.py` (skin, foliage, sky, neons, neutrals), which covers far more of the gamut and
produces a general-purpose look LUT.

## 6. Regularized lattice fitting

### 6.1 Objective (default `method="lattice"`)

Unknowns: offset field $D \in \mathbb{R}^{N^3 \times 3}$, with LUT $= I + D$. Let
$W \in \mathbb{R}^{n \times N^3}$ be the sparse trilinear interpolation matrix (8 non-zeros
per row) for the sample inputs $x_i$, $r_i = y_i - x_i$, $L$ the 7-point 3D graph Laplacian
of the lattice (Neumann boundary), then per channel:

$$
\min_D \ \frac{1}{n}\lVert W D - R \rVert^2 + \lambda \lVert L D \rVert^2 + \mu \lVert D \rVert^2
$$

- The data term asks the LUT to reproduce the transported colours.
- $\lambda \lVert LD \rVert^2$ penalizes curvature (a discrete thin-plate / biharmonic energy).
  It suppresses the per-node noise that causes banding and gives smooth extrapolation into
  colours that the source never contained. `--smoothness` maps to $\lambda$ with a scale that
  makes the default (0.15) independent of lattice size.
- $\mu$ (tiny) makes the system strictly positive definite and gently returns far-away
  unconstrained regions to identity.

Since the trilinear identity lattice reproduces the identity exactly, fitting offsets
rather than absolute values means that $\lambda \to \infty$ gives an affine-like correction
and $\lambda \to 0$ gives an interpolating fit. The normal equations
$(W^\top W / n + \lambda L^\top L + \mu I) D = W^\top R / n$ form one sparse SPD matrix shared
by all three channels; it is factorized once (SuperLU via `scipy.sparse.linalg.factorized`)
and solved for three right-hand sides. For $N = 33$ (35 937 unknowns) this takes about a
second on a laptop.

### 6.2 Neutral-axis monotonicity

After the solve, OKLab lightness along the gray diagonal $(t, t, t)$ is computed. If it ever
decreases, pool-adjacent-violators isotonic regression gives the closest non-decreasing
sequence $\hat L(t)$ (plus a tiny strict slope). The correction $\hat L - L$ is spread to the
whole lattice as a smooth 1D function of each node's input lightness and applied in OKLab,
so gray ramps can never invert or flatten into posterized steps. Finally the table is
clipped to $[0, 1]$.

### 6.3 Alternative fitters

| Method | Idea | Pros | Cons |
| --- | --- | --- | --- |
| `lattice` (default) | Sparse Laplacian-regularized least squares on the lattice | Exact global optimum, fast, linear in samples, smoothness is explicit | Needs SciPy sparse factorization (memory grows at 65^3) |
| `rbf` | Ridge-regularized thin-plate-spline RBF on ~1.5k farthest-point centres, evaluated on nodes | Very smooth, meshless, great with few samples | $O(c^3)$ in centres, slower for large sample sets |
| `neural` | Lattice tensor optimized with Adam in PyTorch (same loss, differentiable trilinear sampling), CPU or CUDA | Extensible to learned/perceptual losses and batches of looks | Iterative, needs `torch`, not bit-for-bit deterministic across devices |

For `size=65` the lattice fitter solves on a 33 lattice and resamples tetrahedrally; the
look is smooth by construction so nothing is lost.

## 7. Diagnostics (`inspect.py`, `palette.py`)

| Metric | Definition | Why |
| --- | --- | --- |
| Gradient energy | mean squared first difference of $(LUT - I)$, in continuous units ($\times (N-1)^2$) | Large values mean aggressive local stretching |
| Curvature energy | mean squared second difference along r, g, b ($\times (N-1)^4$) | High-frequency lattice noise is the main cause of banding |
| Banding risk (0-100) | $100 (1 - e^{-\max(0, \kappa - \kappa_0)/s})$ on RMS curvature $\kappa$, plus penalties for gray reversals and near-zero gray slopes | One number for "is this LUT safe on skies and skin gradients" |
| Monotonicity violations | count of decreases of OKLab $L$ along the gray diagonal, plus fraction of lattice edges where lightness decreases along any input axis | Tone inversions / solarization |
| Gamut clipping % | nodes whose output hits 0 or 1 in a channel while the input coordinate is interior | Lost highlight / shadow detail |
| ColorChecker dE00 | mean / max CIEDE2000 between patches and LUT(patches) | Colour fidelity of the look |
| Skin dE00 | same on Fitzpatrick I-VI lit and shaded patches | Skin-tone drift |
| Tone curve | OKLab $L$ of LUT(gray ramp) | Contrast, lifted blacks, rolled highlights |
| Split toning | mean OKLab $(a, b)$ of LUT(gray ramp) in shadows, midtones and highlights, reported as hue (deg) and chroma | The characteristic tint of a look |

`palette.py` runs seeded k-means++ in OKLab on up to 50k pixels, reports colours by
coverage (hex, OKLCh) and classifies the hue arrangement of the chromatic clusters as
`neutral`, `monochromatic`, `analogous`, `complementary`, `split-complementary`,
`triadic` or `diverse`.

## 8. Presets and procedural scenes

Presets are analytic functions in OKLCh, evaluated on the identity lattice (33^3) and baked:

| Preset | Character |
| --- | --- |
| `warm-portra` | soft contrast, lifted shadows, warm highlights, gentle desaturation of greens, skin-friendly |
| `night-halation` | teal-cyan shadows, red-orange highlight bloom tint, crushed toe, punchy mids |
| `crisp-velvia` | saturated slide-film look: strong chroma with soft roll-off, deep blues, contrast |
| `silver-mono` | panchromatic B&W with red-filter channel mix, S-curve, faint cool shadow toning |

`samples.py` generates seeded, resolution-independent scenes (fractal value noise, soft
shading, depth-of-field bokeh disks, glow via Gaussian blur): `portrait` (golden-hour
subject with skin gradients over warm bokeh), `colorchecker` (24 patches under uneven
light), `landscape` (sky gradient, sun glow, layered hazy ridges, foliage), `neon` (night
street, neon signs with glow, wet-road reflections) and `moodboard` reference looks derived
from them.

## 9. Visual outputs

- **HTML viewer** (`viewer.py`): one self-contained file (images embedded as base64 JPEG, no
  external JS/CSS). Draggable before/after split slider (pointer and keyboard), LUT strength
  slider (opacity blend, which equals the LUT `mix` exactly), preset/scene switcher,
  ColorChecker swatch strip (before/after halves with per-patch dE00) and the inspection
  metrics table.
- **Figures** (`viz.py`, Matplotlib Agg): `before_after_grades.png`,
  `lut_diagnostics_dashboard.png`, `interpolation_and_fit_benchmark.png`.

## 10. Trade-offs and decisions

| Decision | Alternatives considered | Rationale |
| --- | --- | --- |
| OKLab for transport | CIELAB, linear RGB, $l\alpha\beta$ | Better hue linearity than CIELAB, perceptual unlike RGB, cheaper than CAM16 |
| Sliced OT (IDT) | Reinhard mean/std transfer, full discrete OT (EMD), neural style transfer | Matches the full joint distribution (not just moments), $O(n \log n)$, deterministic, no training data or GPUs |
| Global LUT | Local / spatial deep models | Portable to every editor, applies in real time, auditable |
| Regularized lattice | Direct per-pixel binning, nearest-neighbour fill | Binning leaves holes and noise; the regularizer guarantees smoothness and fills gaps sensibly |
| Tetrahedral as default | Trilinear | Neutral-preserving, fewer chroma artifacts; trilinear kept for compatibility and comparison |
| Analytic presets | Shipping binary LUT files | Reviewable code, any lattice size, no licensing concerns |
| Procedural scenes | Bundled stock photos | No copyright issues, tiny repo, deterministic tests |

Future work: `.3dl` export, 1D shaper LUTs for log footage, ACES/Rec.709 working
spaces, a Lightroom `.xmp` profile wrapper and a perceptual (dE-based) loss in the neural
fitter.

## 11. Testing strategy

- **Colour maths**: Sharma CIEDE2000 34-pair table, symmetry, OKLab / CIELAB round trips at
  1e-10 (float64), known reference values (white, black, primaries).
- **`.cube`**: parse/write round trip, red-fastest ordering, comments/TITLE/DOMAIN, every
  validation error path, 17/33/65 sizes.
- **Interpolation**: exact on lattice nodes, identity LUT is identity, tetrahedral equals
  trilinear on affine LUTs, tetrahedral keeps grays neutral where trilinear tints them.
- **Learning**: sliced Wasserstein distance decreases, determinism under seed, skin
  protection lowers skin dE00, smoothness lowers curvature energy, monotonic projection
  removes gray reversals.
- **CLI**: every subcommand end-to-end in a temp directory, including `demo`.
- CI runs `ruff check`, `ruff format --check`, `mypy src` and `pytest` on Python 3.11 and
  3.12, plus an end-to-end demo job that uploads the HTML viewer as an artifact.
