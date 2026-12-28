# tonecraft architecture

tonecraft is an auto colour calibration, grading and mixing studio for photographers and
creatives. People work directly on their **photos**: one-click auto calibration (white
balance, exposure, tone), shoot-wide consistency, scene-aware look recommendations, a
selective OKLCh colour mixer, reference-photo colour matching and a local browser Color
Studio. Under the hood everything runs on one perceptual colour engine (OKLab / CIEDE2000)
and a fast 3D lattice engine; exporting a grade as a `.cube` 3D LUT is an optional pro
feature for people who also want the look in Lightroom, Resolve or Premiere.

This document is the design reference and is kept in sync with the code.

## 1. Goals and non-goals

**Goals**

1. *Photo-first.* Every everyday command takes photos in and writes photos out
   (`auto`, `grade`, `mix`, `match`, `match-shoot`, `suggest`, `studio`). LUT files are an
   export format, not a concept the user has to learn.
2. *Explainable automation.* Auto calibration, shoot harmonization and look
   recommendations always return a plain-English audit of what they changed and why.
3. *Perceptual correctness.* All statistics and distances are computed in OKLab / OKLCh and
   CIELAB, never in gamma-encoded RGB. Colour accuracy is quantified with CIEDE2000.
4. *Skin-tone safety.* White balance, looks, mixes and reference matches all have
   measurable skin protection.
5. *Artifact-free.* Learned colour transforms are fitted to a Laplacian-regularized lattice
   with a monotonic neutral axis, so grades never band, posterize or invert tones.
6. *Local, fast, dependency-light.* NumPy + SciPy + Pillow + Matplotlib; the studio uses the
   standard library HTTP server. No network access, no model downloads, photos never leave
   the machine.
7. *Reproducible.* Every stochastic step takes a seed; benchmark scenes are procedural with
   known ground truth, so every number and figure in the README can be regenerated.

**Non-goals**

- Raw decoding and camera profiling (render raws in darktable / RawTherapee / Lightroom,
  then calibrate and grade the rendered image).
- Masked local retouching (dodging, brushes, generative fill). The only spatial operation is
  the halo-limited local contrast of auto calibration.

## 2. System overview

```mermaid
flowchart LR
    subgraph In["Inputs"]
        PH[Photo / folder / shoot]
        REF[Reference photo<br/>or moodboard]
        UI[Color Studio<br/>browser UI]
    end

    subgraph Photo["Photo workflows"]
        CAL[calibrate.py<br/>auto WB, exposure, tone]
        HAR[harmonize.py<br/>shoot consistency]
        SCN[scene.py + looks.py<br/>analysis, recommender]
        MIX[mixer.py<br/>OKLCh mixer, split toning]
        MAT[pipeline.py<br/>reference match]
    end

    REC[recipe.py<br/>auto -> local contrast -> match -> look -> mix]

    subgraph Engine["Colour engine"]
        CS[color.py<br/>OKLab / CIELAB / CIEDE2000 / skin locus]
        SOT[transfer.py + fitter.py<br/>sliced OT + regularized lattice]
        LUT[cube.py<br/>lattice, tetrahedral interp, .cube I/O]
    end

    subgraph Out["Outputs"]
        IMG[Graded photos]
        AUD[Audit reports / JSON]
        CUBE[.cube export (pro)]
        HTML[Offline viewer + figures]
    end

    PH --> CAL & HAR & SCN
    REF --> MAT
    UI --> STU[studio.py<br/>stdlib HTTP + JSON API] --> REC
    CAL & MAT & SCN & MIX --> REC
    REC --> IMG
    REC --> CUBE
    CAL & HAR & SCN --> AUD
    MAT --> SOT --> LUT
    REC --> LUT
    CS --> CAL & HAR & SCN & MIX & SOT
    IMG --> HTML
```

### Module boundaries

| Module | Responsibility | Depends on |
| --- | --- | --- |
| `color.py` | Colour-space transforms, CIEDE2000, reference targets (ColorChecker, skin set), skin-locus weights, soft gamut mapping | NumPy |
| `calibrate.py` | Illuminant estimation, warm-scene and skin guards, zone-anchored exposure, highlight roll-off, shadow lift, local contrast, vibrance, audit text | `color`, SciPy |
| `harmonize.py` | Per-shot measurement, shoot target (anchor / consensus / neutral), closed-loop per-photo corrections, consistency metrics | `calibrate`, `color` |
| `scene.py` | Scene features (skin regions, key, contrast, colourfulness, warmth, night, sky, foliage, palette) and the look recommender | `calibrate`, `looks`, `palette` |
| `looks.py` / `presets.py` | Six curated looks as analytic OKLCh functions, their scene affinities, cached internal lattices | `cube`, `color` |
| `mixer.py` | `Mix`: exposure, contrast, warmth, tint, vibrance, saturation, 9 colour bands, split toning, skin protection | `color` |
| `recipe.py` | `Recipe`: the shared photo pipeline, render / colour path / LUT bake, (de)serialization, `learn_match` | all photo modules |
| `transfer.py` / `fitter.py` / `pipeline.py` | Reference matching: iterative sliced OT in OKLab with skin protection, regularized lattice fitting | `color`, `cube`, SciPy |
| `cube.py` | `Lut3D` lattice model, trilinear / tetrahedral interpolation, `.cube` I/O, LUT algebra | NumPy |
| `inspect.py` / `palette.py` | Grade health report (banding, monotonicity, clipping, skin / ColorChecker dE00); OKLab palettes and harmony | `color`, `cube` |
| `studio.py` / `studio_ui.py` | Local Color Studio: session store, JSON API, single-page darkroom UI | `recipe`, `scene`, stdlib |
| `imageio.py` | Load / decode / save / encode images, EXIF orientation, folders | Pillow |
| `viewer.py` | Offline before/after HTML viewer | `imageio`, `inspect` |
| `viz.py` / `figures.py` | Benchmarks and README figures (Matplotlib Agg, lazily imported) | everything above |
| `demo.py` / `cli.py` | End-to-end demo and the `tonecraft` command | everything above |

Rules: `color`, `cube`, `mixer`, `calibrate` and `harmonize` are pure array code and never
touch the filesystem; only `imageio`, `viewer`, `viz`, `figures`, `demo`, `studio` and `cli`
do I/O. Every per-pixel step is a vectorized function on `(..., 3)` arrays, which is what
makes the same grade usable on a preview, a 40 MP original, a shoot or a LUT.

## 3. Photo workflows

### 3.1 Auto calibration (`calibrate.py`, `tonecraft auto`)

`estimate_calibration` measures a downscaled copy; `apply_calibration` applies the resulting
`CalibrationParams` to any resolution.

1. **Illuminant.** Shades-of-Gray (Minkowski $p=6$) over well-exposed, non-skin pixels,
   combined in log space with a neutral-highlight estimate (brightest 20% of the 40%
   least-chromatic pixels). Reported as a correlated colour temperature (McCamy) and an
   OKLab green/magenta tint.
2. **Warm-scene guard.** A camera white-balance error shifts highlights and shadows
   together; golden-hour light is warm in the highlights and bluer (skylight) in the
   shadows. The mired gap between highlight and shadow illuminant estimates, and the
   saturated warm content left after full neutralization, decide how much warmth to keep
   (up to 60%).
3. **Skin guard.** When a coherent skin region exists (confident skin pixels that survive a
   morphological opening as a connected region), the strongest correction that keeps skin
   inside the skin locus is chosen. Final gains are luminance preserving (von Kries in
   linear sRGB).
4. **Exposure.** Zone anchoring on the geometric mean of the log-average luminance and the
   median. The exposure-invariant highlight-to-anchor ratio identifies low-key scenes
   (night, stage light), whose target is lowered so their mood survives. Corrections are
   damped (0.8) and limited to +/-1.5 EV.
5. **Tone.** Soft highlight shoulder (tanh, with desaturation towards white instead of hard
   clipping), an OKLab shadow lift that keeps black at black, halo-limited local contrast
   (large-radius unsharp mask on OKLab L with a soft detail limiter and midtone weighting)
   and vibrance that protects skin and already-saturated colours.

Every step except local contrast is per pixel, so a calibration can be baked into a LUT.

### 3.2 Shoot consistency (`harmonize.py`, `tonecraft match-shoot`)

Each photo is summarized by `ShotStats` (illuminant, exposure anchor, OKLab L quantiles
2/25/50/75/98%, median chroma). The target is a hero anchor photo, the robust consensus of
the shoot (per-channel median of log illuminants, median anchor and quantiles) or, with
`--neutral`, a neutralized consensus. Each photo gets a `ShotCorrection`: luminance
preserving WB gains, an exposure offset, a monotone PCHIP tone curve through the quantiles
(60% of the way to the target) and a gently limited chroma scale. Because the illuminant
estimator is content dependent, WB and exposure are refined in a closed loop (two passes on
low-resolution proxies). Consistency is reported as CCT spread, exposure spread and OKLab
cast RMS before and after.

### 3.3 Scene analysis and look recommender (`scene.py`, `looks.py`, `tonecraft suggest`)

`analyze_scene` produces interpretable features in [0, 1]: portrait (skin regions),
bright / dark key, flat / contrasty, colourful / muted, warm / cool light, night (dark
frame with bright light sources), landscape (sky + foliage coverage), plus palette, harmony
and a mood label. Each look declares an affinity in [-1, 1] per feature; the score is
$50 + 50\,\sum_k a_k f_k / \sum_k |a_k|$, minus a penalty proportional to the CIEDE2000
drift the look would cause on the photo's own skin pixels. The top contributions become
the human-readable reasons.

### 3.4 Colour mixer (`mixer.py`, `tonecraft mix`)

A `Mix` applies, in order: warmth / tint gains (luminance-preserving), exposure with a soft
shoulder, an invertible tanh contrast curve on OKLab L, saturation, skin-aware vibrance,
band shifts (Gaussian hue windows on OKLCh, gated by chroma so neutrals never move; the
skin band uses the skin-locus weight), split toning (OKLab a/b offsets weighted by
shadow / highlight masks with a balance pivot), skin protection (restore original skin a/b
while keeping the new lightness) and soft gamut mapping.

### 3.5 Recipes (`recipe.py`)

`Recipe` is the single pipeline used by the CLI, the studio and the demo:
**auto -> local contrast -> reference match -> look (+ blend) -> mix**. `Recipe.color` is
the per-pixel part; `Recipe.render` adds local contrast; `Recipe.to_lut` bakes the colour
part into a lattice for `export-lut`. Looks are evaluated through a cached internal 33^3
lattice (tetrahedral), which reproduces the analytic look to well under 1 dE00 and makes
grading a 24 MP photo take about a second.

### 3.6 Color Studio (`studio.py`, `tonecraft studio`)

A `ThreadingHTTPServer` bound to 127.0.0.1 serves one HTML page (no external assets) and a
JSON API: `/api/upload` (photo or reference, base64), `/api/auto`, `/api/suggest` (ranked
looks with thumbnails), `/api/render` (graded preview for a settings object) and
`/api/export` (full-resolution JPEG / PNG or a `.cube`). Sessions live in a bounded LRU
store. Interaction runs on a <=1280 px preview (debounced, out-of-order responses dropped);
exports re-render the full-resolution original with the identical `Recipe`. The UI offers
Auto-Calibrate with an audit list, recommended looks, look strength and blending, light
sliders, the band mixer, split toning, skin protection, reference matching, a draggable
before/after wipe and hold-Space-to-compare.

## 4. Colour science core

All transforms are vectorized over arrays of shape `(..., 3)` and work in float64 by
default (float32 input is upcast internally and returned as float64 unless noted).

### 4.1 sRGB transfer function

$$
C_{lin} = \begin{cases} C / 12.92 & C \le 0.04045 \\ \left(\frac{C + 0.055}{1.055}\right)^{2.4} & C > 0.04045 \end{cases}
\qquad
C = \begin{cases} 12.92\,C_{lin} & C_{lin} \le 0.0031308 \\ 1.055\,C_{lin}^{1/2.4} - 0.055 & \text{otherwise} \end{cases}
$$

Negative values are handled with a sign-preserving extension so out-of-gamut intermediates
from optimal transport round-trip without NaNs.

### 4.2 OKLab (Ottosson 2020)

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

### 4.3 CIE XYZ, CIELAB and CIEDE2000

Linear sRGB to XYZ uses the IEC 61966-2-1 D65 matrix, CIELAB uses the D65 reference white
with the standard $\epsilon = 216/24389$, $\kappa = 24389/27$ piecewise function.

CIEDE2000 follows Sharma, Wu and Dalal, *The CIEDE2000 color-difference formula:
Implementation notes, supplementary test data, and mathematical observations* (Color
Research & Application, 2005), including the hue-angle edge cases (mean hue when
$|h_1 - h_2| > 180°$, zero-chroma handling). The test suite checks all 34 published test
pairs to four decimals, plus symmetry.

### 4.4 Reference targets

- **ColorChecker 24**: the X-Rite / Macbeth patches in sRGB (D65) as published by X-Rite.
  Used to measure how far a LUT moves well-known reference colours (mean and max dE00).
- **Skin set**: representative lit and shaded patches for Fitzpatrick types I-VI (12
  patches). These are representative rendered sRGB values for auditing, not clinical
  measurements.

### 4.5 Skin-tone locus weight

A smooth weight $w(x) \in [0, 1]$ in OKLab:

$$
w = \exp\left(-\tfrac{1}{2} (\mathbf{c} - \mu)^\top \Sigma^{-1} (\mathbf{c} - \mu)\right) \cdot g(L)
$$

where $\mathbf{c} = (a, b)$, $\mu$ and $\Sigma$ are the mean and (inflated) covariance of the
skin set's chromaticities, and $g(L)$ is a soft lightness gate (logistic ramps at
$L \approx 0.2$ and $L \approx 0.97$) so near-black and specular highlights are not
treated as skin. Being a Gaussian, the mask has no hard edges, which matters: any
discontinuity in the mask becomes a discontinuity in the LUT.

## 5. Lattice engine and `.cube` export (pro)

### 5.1 Data model

`Lut3D(table, title, domain_min, domain_max)` where `table` has shape `(N, N, N, 3)`
indexed `table[r, g, b]`. The `.cube` file stores rows with **red changing fastest**,
then green, then blue; the parser reshapes to `(b, g, r, 3)` and transposes.

### 5.2 `.cube` grammar (Adobe Cube LUT Specification 1.0)

- `TITLE "text"` (optional), `LUT_3D_SIZE N` (2 <= N <= 256),
  `DOMAIN_MIN r g b`, `DOMAIN_MAX r g b` (optional, default 0 and 1),
  `#` comments and blank lines anywhere, then exactly $N^3$ data rows of three floats.
- Strict validation: wrong row count, non-numeric or non-finite values, wrong arity,
  `DOMAIN_MIN >= DOMAIN_MAX`, duplicate keywords and `LUT_1D_SIZE` (1D LUTs are not
  supported) raise `CubeFormatError` with the offending line number.
- Writer emits a comment header, `TITLE`, `LUT_3D_SIZE`, domain lines and rows with
  6 decimals, which round-trips at better than 1e-6.

### 5.3 Interpolation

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

### 5.4 LUT algebra

- `identity(N)`; `mix(lut, s) = (1 - s) I + s L` (opacity, applied to the table, which is
  exact because both interpolators are linear in the node values);
- `blend(a, b, w)` resamples `b` to `a`'s size when needed;
- `compose(a, b)` = `b(a(x))`, evaluated by pushing `a`'s nodes through `b` with
  tetrahedral interpolation;
- `resample(lut, N)` and `normalize_domain(lut)` (rebake a non-unit domain onto [0, 1]).

## 6. Reference-photo matching

### 6.1 Pipeline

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

### 6.2 Iterative sliced optimal transport (IDT)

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

### 6.3 Strength controls and skin protection

With displacement $\delta = X_{OT} - X$ split into lightness $\delta_L$ and chroma
$\delta_{ab}$:

$$
y = x + (1 - p\,w(x)) \odot (\alpha_L \delta_L,\ \alpha_C \delta_{ab})
$$

where $\alpha_L, \alpha_C$ are luminance and chroma transport strengths, $p \in [0, 1]$ is
`--protect-skin` and $w$ the skin weight of the **source** colour (section 4.5). Protection
is applied to the displacement field, not as a post-hoc image mask, so the result is still a
pure colour-to-colour function and can be baked into a LUT.

### 6.4 Source: photo or neutral calibration set

`--source <img>` learns "make *this* photo look like the reference". That map is only
constrained on colours present in the source; the regularizer fills the rest.
`--source neutral` uses a built-in calibration set made of the procedural scenes from
`samples.py` (skin, foliage, sky, neons, neutrals), which covers far more of the gamut and
produces a general-purpose look LUT.

## 7. Regularized lattice fitting

### 7.1 Objective (default `method="lattice"`)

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

### 7.2 Neutral-axis monotonicity

After the solve, OKLab lightness along the gray diagonal $(t, t, t)$ is computed. If it ever
decreases, pool-adjacent-violators isotonic regression gives the closest non-decreasing
sequence $\hat L(t)$ (plus a tiny strict slope). The correction $\hat L - L$ is spread to the
whole lattice as a smooth 1D function of each node's input lightness and applied in OKLab,
so gray ramps can never invert or flatten into posterized steps. Finally the table is
clipped to $[0, 1]$.

### 7.3 Alternative fitters

| Method | Idea | Pros | Cons |
| --- | --- | --- | --- |
| `lattice` (default) | Sparse Laplacian-regularized least squares on the lattice | Exact global optimum, fast, linear in samples, smoothness is explicit | Needs SciPy sparse factorization (memory grows at 65^3) |
| `rbf` | Ridge-regularized thin-plate-spline RBF on ~1.5k farthest-point centres, evaluated on nodes | Very smooth, meshless, great with few samples | $O(c^3)$ in centres, slower for large sample sets |
| `neural` | Lattice tensor optimized with Adam in PyTorch (same loss, differentiable trilinear sampling), CPU or CUDA | Extensible to learned/perceptual losses and batches of looks | Iterative, needs `torch`, not bit-for-bit deterministic across devices |

For `size=65` the lattice fitter solves on a 33 lattice and resamples tetrahedrally; the
look is smooth by construction so nothing is lost.

## 8. Diagnostics (`inspect.py`, `palette.py`)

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

## 9. Curated looks and procedural scenes

Looks are analytic functions in OKLCh, evaluated through a cached 33^3 lattice:

| Look | Character |
| --- | --- |
| `clean-editorial` | bright, airy and neutral: lifted midtones, true whites, restrained colour |
| `moody-cinema` | faded blacks, muted and shifted greens, teal shadows, warm skin midtones |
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

## 10. Visual outputs

- **HTML viewer** (`viewer.py`): one self-contained file (images embedded as base64 JPEG, no
  external JS/CSS). Draggable before/after split slider (pointer and keyboard), LUT strength
  slider (opacity blend, which equals the LUT `mix` exactly), preset/scene switcher,
  ColorChecker swatch strip (before/after halves with per-patch dE00) and the inspection
  metrics table.
- **Figures** (`viz.py`, `figures.py`, Matplotlib Agg): `auto_calibrate.png`,
  `shoot_consistency.png`, `look_recommender.png`, `before_after_grades.png`,
  `lut_diagnostics_dashboard.png`, `interpolation_and_fit_benchmark.png`.
- **Color Studio** (`studio_ui.py`): see section 3.6.

## 11. Trade-offs and decisions

| Decision | Alternatives considered | Rationale |
| --- | --- | --- |
| OKLab for transport | CIELAB, linear RGB, $l\alpha\beta$ | Better hue linearity than CIELAB, perceptual unlike RGB, cheaper than CAM16 |
| Sliced OT (IDT) | Reinhard mean/std transfer, full discrete OT (EMD), neural style transfer | Matches the full joint distribution (not just moments), $O(n \log n)$, deterministic, no training data or GPUs |
| Photo-first API, LUT as export | LUT files as the main artifact | Most photographers think in photos and sliders; LUTs remain available for cross-app work |
| Interpretable recommender | Learned aesthetic model | Works offline with no training data, explains itself, easy to extend with a new look's affinities |
| Closed-loop shoot refinement | Single-pass correction | The illuminant estimator is content dependent; two cheap proxy passes remove the residual |
| stdlib HTTP studio | Electron / web framework | Zero extra dependencies, starts instantly, nothing leaves localhost |
| Global colour engine | Local / spatial deep models | Portable, real time, auditable; local contrast is the one deliberate spatial step |
| Regularized lattice | Direct per-pixel binning, nearest-neighbour fill | Binning leaves holes and noise; the regularizer guarantees smoothness and fills gaps sensibly |
| Tetrahedral as default | Trilinear | Neutral-preserving, fewer chroma artifacts; trilinear kept for compatibility and comparison |
| Analytic looks | Shipping binary LUT files | Reviewable code, any lattice size, no licensing concerns |
| Procedural scenes | Bundled stock photos | No copyright issues, tiny repo, deterministic tests |

Future work: `.3dl` export, 1D shaper LUTs for log footage, ACES/Rec.709 working
spaces, a Lightroom `.xmp` profile wrapper and a perceptual (dE-based) loss in the neural
fitter.

## 12. Testing strategy

- **Colour maths**: Sharma CIEDE2000 34-pair table, symmetry, OKLab / CIELAB round trips at
  1e-10 (float64), known reference values (white, black, primaries).
- **`.cube`**: parse/write round trip, red-fastest ordering, comments/TITLE/DOMAIN, every
  validation error path, 17/33/65 sizes.
- **Interpolation**: exact on lattice nodes, identity LUT is identity, tetrahedral equals
  trilinear on affine LUTs, tetrahedral keeps grays neutral where trilinear tints them.
- **Learning**: sliced Wasserstein distance decreases, determinism under seed, skin
  protection lowers skin dE00, smoothness lowers curvature energy, monotonic projection
  removes gray reversals.
- **Auto calibration**: casts removed on neutral patches, consistency across simulated
  camera errors, low-key scenes keep their mood, golden-hour guard, skin guard, identity at
  strength 0.
- **Shoot consistency**: ground-truth recovery on drifting shoots, anchor untouched,
  consensus / neutral / external anchor, strength 0 is identity.
- **Recommender and mixer**: expected top look per scene type, bounded features, band
  selectivity (neutrals untouched), skin protection, split toning, LUT-bake fidelity.
- **Studio**: every API endpoint over a real socket (upload, auto, suggest, render,
  reference match, JPEG / PNG / cube export) and every error path (400 / 404 / bounded
  sessions).
- **CLI**: every subcommand end-to-end in a temp directory, including `demo`.
- CI runs `ruff check`, `ruff format --check`, `mypy src` and `pytest` on Python 3.11 and
  3.12, plus an end-to-end demo job that uploads the HTML viewer as an artifact.
