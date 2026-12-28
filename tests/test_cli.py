from __future__ import annotations

import json

import numpy as np
import pytest

from tonecraft import cli, cube, imageio, samples
from tonecraft.calibrate import apply_cast
from tonecraft.figures import drifting_shoot


@pytest.fixture(scope="module")
def photos(tmp_path_factory):
    d = tmp_path_factory.mktemp("photos")
    imageio.save_image(d / "portrait.jpg", samples.portrait(90, 135, seed=1))
    imageio.save_image(d / "landscape.png", samples.landscape(90, 135, seed=2))
    ref = d.parent / "ref.jpg"
    imageio.save_image(ref, samples.reference("teal-orange", 90, 135))
    return d, ref


@pytest.fixture(scope="module")
def shoot_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("shoot")
    _, shots, _ = drifting_shoot(4, 80, 120)
    for i, s in enumerate(shots):
        imageio.save_image(d / f"frame_{i}.png", s)
    return d


def run(capsys, *argv):
    code = cli.main([str(a) for a in argv])
    out = capsys.readouterr()
    return code, out.out, out.err


def test_version_and_help(capsys):
    with pytest.raises(SystemExit) as e:
        cli.main(["--version"])
    assert e.value.code == 0
    assert "tonecraft" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        cli.main([])


def test_auto_single_and_json(tmp_path, photos, capsys):
    d, _ = photos
    bad = tmp_path / "bad.png"
    imageio.save_image(bad, apply_cast(samples.colorchecker(90, 135), (1.35, 1.0, 0.62), -0.7))
    code, out, _ = run(capsys, "auto", bad, "--out", tmp_path / "fixed.png")
    assert code == 0 and (tmp_path / "fixed.png").exists()
    assert "Neutralized" in out and "Brightened" in out
    code, out, _ = run(
        capsys, "auto", d, "--out", tmp_path / "autos", "--json", "--no-local-contrast"
    )
    data = json.loads(out)
    assert len(data) == 2 and all(r["params"]["local_contrast"] == 0 for r in data)
    assert sorted(p.name for p in (tmp_path / "autos").iterdir()) == [
        "landscape_tonecraft.png",
        "portrait_tonecraft.jpg",
    ]


def test_grade_with_and_without_look(tmp_path, photos, capsys):
    d, _ = photos
    code, out, _ = run(capsys, "grade", d / "portrait.jpg", "--out", tmp_path / "a.jpg")
    assert code == 0 and "(recommended)" in out and "warm-portra" in out
    code, out, _ = run(
        capsys,
        "grade",
        d,
        "--out",
        tmp_path / "g",
        "--look",
        "moody-cinema",
        "--strength",
        "0.7",
        "--blend",
        "silver-mono",
        "--blend-weight",
        "0.25",
        "--auto",
        "--warmth",
        "0.2",
    )
    assert code == 0 and "2 photo(s)" in out and "auto calibration" in out


def test_grade_strength_zero_is_identity(tmp_path, photos, capsys):
    d, _ = photos
    dst = tmp_path / "same.png"
    run(
        capsys,
        "grade",
        d / "landscape.png",
        "--out",
        dst,
        "--look",
        "crisp-velvia",
        "--strength",
        "0",
    )
    a = imageio.load_image(d / "landscape.png")
    assert np.abs(a - imageio.load_image(dst)).max() <= 1.5 / 255


def test_mix(tmp_path, photos, capsys):
    d, _ = photos
    code, out, _ = run(
        capsys,
        "mix",
        d / "landscape.png",
        "--out",
        tmp_path / "m.png",
        "--band",
        "blues=-10,1.3",
        "--band",
        "greens=8",
        "--shadows",
        "220:0.4",
        "--highlights",
        "60:0.3",
        "--vibrance",
        "0.3",
        "--skin-protect",
        "0.5",
        "--contrast",
        "0.2",
    )
    assert code == 0 and "colour mix" in out
    assert (
        np.abs(
            imageio.load_image(tmp_path / "m.png") - imageio.load_image(d / "landscape.png")
        ).mean()
        > 0.01
    )
    with pytest.raises(SystemExit):
        cli.main(["mix", str(d), "--out", "x", "--band", "teal=4"])
    with pytest.raises(SystemExit):
        cli.main(["mix", str(d), "--out", "x", "--shadows", "220"])
    with pytest.raises(SystemExit):
        cli.main(["mix", str(d), "--out", "x", "--warmth", "3"])


def test_match_and_save_lut(tmp_path, photos, capsys):
    d, ref = photos
    code, out, _ = run(
        capsys,
        "match",
        d / "portrait.jpg",
        "--reference",
        ref,
        "--out",
        tmp_path / "mt.jpg",
        "--save-lut",
        tmp_path / "match.cube",
    )
    assert code == 0 and "matched 1 photo(s)" in out
    assert cube.read_cube(tmp_path / "match.cube").size == 33


def test_match_shoot(tmp_path, shoot_dir, capsys):
    code, out, _ = run(
        capsys, "match-shoot", shoot_dir, "--out", tmp_path / "s", "--anchor", "frame_0.png"
    )
    assert code == 0 and "exposure spread" in out
    assert len(list((tmp_path / "s").iterdir())) == 4
    code, out, _ = run(
        capsys, "match-shoot", shoot_dir, "--out", tmp_path / "s2", "--neutral", "--json"
    )
    data = json.loads(out)
    assert data["spread_after"]["exposure_std_ev"] < data["spread_before"]["exposure_std_ev"]


def test_match_shoot_needs_two_photos(tmp_path, photos, capsys):
    d, _ = photos
    code, _, err = run(capsys, "match-shoot", d / "portrait.jpg", "--out", tmp_path / "x")
    assert code == 1 and "at least two" in err


def test_suggest(tmp_path, photos, capsys):
    d, _ = photos
    code, out, _ = run(capsys, "suggest", d / "portrait.jpg", "--compare", tmp_path / "s.html")
    assert code == 0 and out.splitlines()[1].startswith("1. warm-portra")
    assert (tmp_path / "s.html").exists()
    code, out, _ = run(capsys, "suggest", d / "landscape.png", "--json", "--top", "2", "--auto")
    data = json.loads(out)
    assert len(data["recommendations"]) == 2 and "mood" in data["analysis"]


def test_looks_palette_compare(tmp_path, photos, capsys):
    d, _ = photos
    code, out, _ = run(capsys, "looks")
    assert code == 0 and "clean-editorial" in out and "moody-cinema" in out
    code, out, _ = run(capsys, "palette", d / "portrait.jpg", "--colors", "4")
    assert code == 0 and "harmony" in out
    code, out, _ = run(capsys, "palette", d, "--colors", "3", "--json")
    assert len(json.loads(out)["colors"]) == 3
    code, _, _ = run(
        capsys, "compare", d, "--look", "warm-portra", "silver-mono", "--out", tmp_path / "c.html"
    )
    assert code == 0 and "data:image/" in (tmp_path / "c.html").read_text()


def test_export_lut_variants(tmp_path, photos, capsys):
    d, ref = photos
    code, out, _ = run(
        capsys, "export-lut", "--look", "warm-portra", "--size", "17", "--out", tmp_path / "p.cube"
    )
    assert code == 0 and cube.read_cube(tmp_path / "p.cube").size == 17 and "verdict" in out
    code, out, _ = run(
        capsys,
        "export-lut",
        "--reference",
        ref,
        "--auto-from",
        d / "portrait.jpg",
        "--warmth",
        "0.2",
        "--size",
        "17",
        "--out",
        tmp_path / "r.cube",
    )
    assert code == 0 and "reference match" in out and "local contrast" in out
    with pytest.raises(SystemExit):
        cli.main(["export-lut", "--size", "1", "--out", "x.cube"])


def test_lut_tools(tmp_path, photos, capsys):
    d, _ = photos
    a, b = tmp_path / "a.cube", tmp_path / "b.cube"
    cli.main(["export-lut", "--look", "warm-portra", "--size", "17", "--out", str(a)])
    cli.main(["export-lut", "--look", "silver-mono", "--size", "17", "--out", str(b)])
    capsys.readouterr()
    code, out, _ = run(capsys, "lut", "inspect", a)
    assert code == 0 and "verdict" in out.lower()
    assert json.loads(run(capsys, "lut", "inspect", a, "--json")[1])["verdict"] in {
        "healthy",
        "caution",
        "risky",
    }
    cube.write_cube(cube.from_function(lambda x: 1.0 - x, 9), tmp_path / "neg.cube")
    assert run(capsys, "lut", "inspect", tmp_path / "neg.cube", "--strict")[0] == 2
    code, _, _ = run(
        capsys,
        "lut",
        "blend",
        a,
        b,
        "--weight",
        "0.25",
        "--strength",
        "0.8",
        "--out",
        tmp_path / "m.cube",
    )
    assert code == 0 and cube.read_cube(tmp_path / "m.cube").size == 17
    code, _, _ = run(capsys, "lut", "chain", a, b, "--size", "9", "--out", tmp_path / "c.cube")
    assert code == 0 and cube.read_cube(tmp_path / "c.cube").size == 9
    code, out, _ = run(
        capsys, "lut", "apply", a, d, "--out", tmp_path / "applied", "--interp", "trilinear"
    )
    assert code == 0 and len(list((tmp_path / "applied").iterdir())) == 2


def test_clean_errors(tmp_path, capsys):
    code, _, err = run(capsys, "auto", tmp_path / "nope.jpg", "--out", tmp_path / "x.jpg")
    assert code == 1 and "tonecraft: error" in err
    p = tmp_path / "broken.cube"
    p.write_text("LUT_3D_SIZE 2\n0 0 0\n")
    code, _, err = run(capsys, "lut", "inspect", p)
    assert code == 1 and "error" in err
