from __future__ import annotations

import numpy as np
import pytest

from tonecraft import cube
from tonecraft.cube import CubeFormatError, Lut3D


def random_lut(size: int = 9, seed: int = 0, amount: float = 0.2) -> Lut3D:
    rng = np.random.default_rng(seed)
    t = cube.lattice_coords(size) + rng.normal(0, amount, size=(size, size, size, 3))
    return Lut3D(np.clip(t, 0, 1), title="random")


def saturating_lut(size: int = 9) -> Lut3D:
    """A LUT that boosts saturation but keeps neutral nodes exactly neutral."""

    def fn(rgb):
        mean = rgb.mean(axis=-1, keepdims=True)
        return np.clip(mean + 1.8 * (rgb - mean), 0, 1)

    return cube.from_function(fn, size)


# ---------------------------------------------------------------- model


def test_identity_shape_and_values():
    lut = cube.identity(17)
    assert lut.size == 17
    assert lut.table.shape == (17, 17, 17, 3)
    np.testing.assert_allclose(lut.table[16, 0, 8], [1.0, 0.0, 0.5])


@pytest.mark.parametrize("shape", [(4, 4, 3), (4, 4, 5, 3), (4, 4, 4, 2)])
def test_lut_rejects_bad_shapes(shape):
    with pytest.raises(ValueError):
        Lut3D(np.zeros(shape))


def test_lut_rejects_nonfinite_and_bad_domain():
    t = cube.lattice_coords(3)
    t[0, 0, 0, 0] = np.nan
    with pytest.raises(ValueError):
        Lut3D(t)
    with pytest.raises(ValueError):
        Lut3D(cube.lattice_coords(3), domain_min=np.ones(3), domain_max=np.ones(3))


def test_from_function_requires_callable():
    with pytest.raises(TypeError):
        cube.from_function(42, 5)


# ---------------------------------------------------------------- .cube I/O


@pytest.mark.parametrize("size", cube.STANDARD_SIZES)
def test_cube_round_trip_standard_sizes(size, tmp_path):
    lut = random_lut(size, seed=size, amount=0.05)
    lut.title = f"look {size}"
    path = cube.write_cube(lut, tmp_path / f"look{size}.cube")
    back = cube.read_cube(path)
    assert back.size == size
    assert back.title == f"look {size}"
    np.testing.assert_allclose(back.table, lut.table, atol=1e-6)


def test_cube_red_changes_fastest():
    lut = cube.identity(2)
    text = cube.format_cube(lut)
    rows = [ln for ln in text.splitlines() if ln and ln[0].isdigit()]
    assert rows[0] == "0.000000 0.000000 0.000000"
    assert rows[1] == "1.000000 0.000000 0.000000"
    assert rows[2] == "0.000000 1.000000 0.000000"
    assert rows[4] == "0.000000 0.000000 1.000000"


def test_parse_comments_title_domain():
    text = """
# a comment
TITLE "My Look"
LUT_3D_SIZE 2
DOMAIN_MIN 0 0 0
DOMAIN_MAX 2 2 2   # trailing comment
0 0 0
2 0 0
0 2 0
2 2 0

0 0 2
2 0 2
0 2 2
2 2 2
"""
    lut = cube.parse_cube(text)
    assert lut.title == "My Look"
    np.testing.assert_allclose(lut.domain_max, [2, 2, 2])
    np.testing.assert_allclose(lut([1.0, 0.5, 2.0]), [1.0, 0.5, 2.0])


def test_parse_ignores_unknown_keywords():
    rows = "\n".join(
        " ".join(map(str, r)) for r in cube.identity(2).table.transpose(2, 1, 0, 3).reshape(-1, 3)
    )
    lut = cube.parse_cube("LUT_IN_VIDEO_RANGE\nLUT_3D_SIZE 2\n" + rows)
    assert lut.size == 2


@pytest.mark.parametrize(
    ("text", "match"),
    [
        ("0 0 0\n", "missing LUT_3D_SIZE"),
        ("LUT_3D_SIZE 2\n0 0 0\n", "expected 8"),
        ("LUT_3D_SIZE x\n", "not an integer"),
        ("LUT_3D_SIZE 1\n", "must be in"),
        ("LUT_3D_SIZE 2 3\n", "one integer"),
        ("LUT_1D_SIZE 16\n", "1D LUTs"),
        ("LUT_3D_SIZE 2\nLUT_3D_SIZE 2\n", "duplicate"),
        ("LUT_3D_SIZE 2\n0 0\n", "needs 3 values"),
        ("LUT_3D_SIZE 2\n0 0 nan\n", "non-finite"),
        ("LUT_3D_SIZE 2\n0 0 abc\n", "non-numeric"),
        ("LUT_3D_SIZE 2\nDOMAIN_MIN 0 0\n", "DOMAIN_MIN needs 3"),
        ("LUT_3D_SIZE 2\n0 0 0\nTITLE late\n", "after table data"),
    ],
)
def test_parse_validation_errors(text, match):
    with pytest.raises(CubeFormatError, match=match):
        cube.parse_cube(text)


def test_parse_rejects_inverted_domain():
    body = "\n".join("0 0 0" for _ in range(8))
    with pytest.raises(CubeFormatError, match="DOMAIN_MIN"):
        cube.parse_cube(f"LUT_3D_SIZE 2\nDOMAIN_MIN 1 1 1\nDOMAIN_MAX 0 0 0\n{body}")


def test_parse_error_reports_line_number():
    with pytest.raises(CubeFormatError, match="line 3"):
        cube.parse_cube("TITLE x\nLUT_3D_SIZE 2\n0 0 zz\n")


def test_format_cube_comments_and_title_quotes():
    lut = cube.identity(2, title='say "hi"')
    text = cube.format_cube(lut, comments=("hello",))
    assert text.startswith("# hello")
    assert "TITLE \"say 'hi'\"" in text


# ---------------------------------------------------------------- interpolation


@pytest.mark.parametrize("interp", ["tetrahedral", "trilinear"])
def test_identity_lut_is_identity(interp):
    rng = np.random.default_rng(1)
    x = rng.uniform(0, 1, size=(5000, 3))
    np.testing.assert_allclose(cube.apply(cube.identity(17), x, interp=interp), x, atol=1e-12)


@pytest.mark.parametrize("interp", ["tetrahedral", "trilinear"])
def test_interpolation_exact_on_nodes(interp):
    lut = random_lut(9)
    coords = cube.lattice_coords(9)
    np.testing.assert_allclose(cube.apply(lut, coords, interp=interp), lut.table, atol=1e-12)


def test_tetrahedral_equals_trilinear_on_affine_lut():
    m = np.array([[0.9, 0.1, 0.0], [0.05, 0.8, 0.15], [0.0, 0.2, 0.7]])
    lut = cube.from_function(lambda x: x @ m.T + 0.02, 9)
    x = np.random.default_rng(2).uniform(0, 1, size=(4000, 3))
    a = cube.apply_tetrahedral(lut, x)
    b = cube.apply_trilinear(lut, x)
    np.testing.assert_allclose(a, b, atol=1e-12)
    np.testing.assert_allclose(a, x @ m.T + 0.02, atol=1e-12)


def test_tetrahedral_keeps_grays_neutral_trilinear_tints_them():
    lut = saturating_lut(9)
    t = np.linspace(0, 1, 257)
    grays = np.stack([t, t, t], axis=-1)
    tet = cube.apply_tetrahedral(lut, grays)
    tri = cube.apply_trilinear(lut, grays)
    tet_spread = np.max(tet.max(axis=1) - tet.min(axis=1))
    np.testing.assert_allclose(tet, grays, atol=1e-12)
    assert tet_spread < 1e-12
    # Trilinear pulls in clipped off-axis corners, moving grays off their values.
    assert np.max(np.abs(tri - grays)) > 1e-3


def test_tetrahedral_is_continuous_across_tetra_boundaries():
    lut = random_lut(5, seed=7)
    eps = 1e-9
    base = np.array([[0.3, 0.3, 0.3], [0.4, 0.45, 0.45], [0.6, 0.55, 0.6]])
    for delta in np.eye(3):
        a = cube.apply_tetrahedral(lut, base + eps * delta)
        b = cube.apply_tetrahedral(lut, base - eps * delta)
        assert np.max(np.abs(a - b)) < 1e-6


def test_apply_clips_out_of_domain_inputs():
    lut = random_lut(5)
    np.testing.assert_allclose(lut([[-1.0, 2.0, 0.0]]), lut([[0.0, 1.0, 0.0]]))


def test_apply_preserves_image_shape():
    img = np.random.default_rng(3).uniform(0, 1, size=(7, 11, 3))
    assert cube.apply(random_lut(5), img).shape == (7, 11, 3)


def test_apply_rejects_unknown_interp_and_bad_shape():
    with pytest.raises(ValueError):
        cube.apply(cube.identity(3), np.zeros((2, 3)), interp="cubic")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        cube.apply(cube.identity(3), np.zeros((2, 4)))


def test_apply_image_strength_and_chunking():
    img = np.random.default_rng(4).uniform(0, 1, size=(30, 20, 3))
    lut = saturating_lut(9)
    full = cube.apply_image(lut, img, chunk=7)
    np.testing.assert_allclose(full, np.clip(cube.apply(lut, img), 0, 1))
    half = cube.apply_image(lut, img, strength=0.5)
    np.testing.assert_allclose(half, np.clip(img + 0.5 * (cube.apply(lut, img) - img), 0, 1))
    np.testing.assert_allclose(cube.apply_image(lut, img, strength=0.0), img)


# ---------------------------------------------------------------- algebra


def test_mix_equals_image_space_opacity():
    lut = saturating_lut(9)
    x = np.random.default_rng(5).uniform(0, 1, size=(1000, 3))
    mixed = cube.mix(lut, 0.3)
    np.testing.assert_allclose(mixed(x), x + 0.3 * (lut(x) - x), atol=1e-12)
    np.testing.assert_allclose(cube.mix(lut, 0.0).table, cube.identity(9).table)
    with pytest.raises(ValueError):
        cube.mix(lut, -0.1)


def test_blend_endpoints_and_midpoint():
    a, b = random_lut(9, 1), random_lut(9, 2)
    np.testing.assert_allclose(cube.blend(a, b, 0.0).table, a.table)
    np.testing.assert_allclose(cube.blend(a, b, 1.0).table, b.table)
    np.testing.assert_allclose(cube.blend(a, b, 0.5).table, (a.table + b.table) / 2)
    with pytest.raises(ValueError):
        cube.blend(a, b, 1.5)


def test_blend_resamples_mismatched_sizes():
    a = cube.identity(17)
    b = saturating_lut(9)
    out = cube.blend(a, b, 1.0)
    assert out.size == 17
    x = np.random.default_rng(6).uniform(0, 1, size=(200, 3))
    np.testing.assert_allclose(out(x), b(x), atol=0.03)


def test_compose_with_identity_is_noop():
    lut = random_lut(9, amount=0.05)
    out = cube.compose(lut, cube.identity(9))
    np.testing.assert_allclose(out.table, lut.table, atol=1e-12)
    out2 = cube.compose(cube.identity(9), lut)
    np.testing.assert_allclose(out2.table, lut.table, atol=1e-12)


def test_compose_order_matters():
    gain = cube.from_function(lambda x: np.clip(x * 1.5, 0, 1), 17)
    gamma = cube.from_function(lambda x: x**2, 17)
    x = np.array([[0.5, 0.5, 0.5]])
    np.testing.assert_allclose(cube.compose(gain, gamma)(x), [[0.5625] * 3], atol=1e-3)
    np.testing.assert_allclose(cube.compose(gamma, gain)(x), [[0.375] * 3], atol=1e-3)


def test_resample_and_normalize_domain():
    lut = Lut3D(cube.lattice_coords(5) * 2.0, domain_max=np.full(3, 2.0))
    norm = cube.normalize_domain(lut)
    np.testing.assert_allclose(norm.domain_max, [1, 1, 1])
    # The [0, 1] part of an identity over [0, 2] is the identity.
    np.testing.assert_allclose(norm.table, cube.lattice_coords(5), atol=1e-12)
    up = cube.resample(cube.identity(5), 33)
    assert up.size == 33
    np.testing.assert_allclose(up.table, cube.identity(33).table, atol=1e-12)


def test_clip_and_copy():
    lut = Lut3D(cube.lattice_coords(3) * 2 - 0.5)
    c = cube.clip(lut)
    assert c.table.min() == 0.0 and c.table.max() == 1.0
    cp = lut.copy()
    cp.table[0, 0, 0] = 9
    assert lut.table[0, 0, 0, 0] != 9
