from __future__ import annotations

import json

import numpy as np
import pytest

from tonecraft import cli, cube, imageio, samples


@pytest.fixture(scope="module")
def photos(tmp_path_factory):
    d = tmp_path_factory.mktemp("photos")
    imageio.save_image(d / "portrait.jpg", samples.portrait(80, 120, seed=1))
    imageio.save_image(d / "landscape.png", samples.landscape(80, 120, seed=2))
    ref = d.parent / "ref.jpg"
    imageio.save_image(ref, samples.reference("teal-orange", 80, 120))
    return d, ref


def run(capsys, *argv):
    code = cli.main(list(argv))
    out = capsys.readouterr()
    return code, out.out, out.err


def test_version_and_help(capsys):
    with pytest.raises(SystemExit) as e:
        cli.main(["--version"])
    assert e.value.code == 0
    assert "tonecraft" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        cli.main([])


def test_preset_list_and_write(tmp_path, capsys):
    code, out, _ = run(capsys, "preset", "--list")
    assert code == 0 and "warm-portra" in out and "silver-mono" in out
    dst = tmp_path / "p.cube"
    code, out, _ = run(capsys, "preset", "warm-portra", "--size", "17", "--out", str(dst))
    assert code == 0 and cube.read_cube(dst).size == 17


def test_preset_rejects_bad_size(capsys):
    with pytest.raises(SystemExit):
        cli.main(["preset", "warm-portra", "--size", "1"])


def test_extract_json(tmp_path, photos, capsys):
    _, ref = photos
    dst = tmp_path / "look.cube"
    code, out, _ = run(
        capsys,
        "extract",
        "--reference",
        str(ref),
        "--out",
        str(dst),
        "--size",
        "17",
        "--iterations",
        "8",
        "--json",
    )
    assert code == 0
    data = json.loads(out)
    assert data["extraction"]["swd_after"] < data["extraction"]["swd_before"]
    assert data["inspection"]["verdict"] in {"healthy", "caution", "risky"}
    lut = cube.read_cube(dst)
    assert lut.size == 17 and lut.title == "look"


def test_extract_text_from_source_folder(tmp_path, photos, capsys):
    d, ref = photos
    dst = tmp_path / "look2.cube"
    code, out, _ = run(
        capsys,
        "extract",
        "--reference",
        str(ref),
        "--source",
        str(d),
        "--out",
        str(dst),
        "--size",
        "9",
        "--iterations",
        "6",
    )
    assert code == 0 and "wrote" in out and "verdict" in out


def test_apply_single_and_folder(tmp_path, photos, capsys):
    d, _ = photos
    lut = tmp_path / "w.cube"
    cli.main(["preset", "night-halation", "--size", "17", "--out", str(lut)])
    single = tmp_path / "one.jpg"
    code, out, _ = run(
        capsys, "apply", "--lut", str(lut), "--input", str(d / "portrait.jpg"), "--out", str(single)
    )
    assert code == 0 and single.exists()
    outdir = tmp_path / "graded"
    code, out, _ = run(
        capsys,
        "apply",
        "--lut",
        str(lut),
        "--input",
        str(d),
        "--out",
        str(outdir),
        "--interp",
        "trilinear",
        "--strength",
        "0.5",
    )
    assert code == 0
    names = sorted(p.name for p in outdir.iterdir())
    assert names == ["landscape_graded.png", "portrait_graded.jpg"]
    assert "2 image(s)" in out


def test_apply_strength_zero_is_identity(tmp_path, photos, capsys):
    d, _ = photos
    lut = tmp_path / "v.cube"
    cli.main(["preset", "crisp-velvia", "--size", "17", "--out", str(lut)])
    dst = tmp_path / "same.png"
    cli.main(
        [
            "apply",
            "--lut",
            str(lut),
            "--input",
            str(d / "landscape.png"),
            "--out",
            str(dst),
            "--strength",
            "0",
        ]
    )
    a = imageio.load_image(d / "landscape.png")
    b = imageio.load_image(dst)
    assert np.abs(a - b).max() <= 1.5 / 255


def test_inspect_text_json_and_strict(tmp_path, capsys):
    lut = tmp_path / "id.cube"
    cube.write_cube(cube.identity(9), lut)
    code, out, _ = run(capsys, "inspect", str(lut))
    assert code == 0 and "verdict" in out.lower()
    code, out, _ = run(capsys, "inspect", str(lut), "--json")
    assert json.loads(out)["verdict"] == "healthy"
    # an inverted LUT is risky: plain inspect still exits 0, --strict exits 2
    cube.write_cube(cube.from_function(lambda x: 1.0 - x, 9), tmp_path / "neg.cube")
    code, out, _ = run(capsys, "inspect", str(tmp_path / "neg.cube"))
    assert code == 0 and "RISKY" in out
    code, _, _ = run(capsys, "inspect", str(tmp_path / "neg.cube"), "--strict")
    assert code == 2
    code, _, _ = run(capsys, "inspect", str(lut), "--strict")
    assert code == 0


def test_blend_and_chain(tmp_path, capsys):
    a, b = tmp_path / "a.cube", tmp_path / "b.cube"
    cli.main(["preset", "warm-portra", "--size", "17", "--out", str(a)])
    cli.main(["preset", "silver-mono", "--size", "17", "--out", str(b)])
    capsys.readouterr()
    code, _, _ = run(
        capsys,
        "blend",
        str(a),
        str(b),
        "--weight",
        "0.25",
        "--strength",
        "0.8",
        "--out",
        str(tmp_path / "m.cube"),
    )
    assert code == 0 and cube.read_cube(tmp_path / "m.cube").size == 17
    code, _, _ = run(
        capsys, "chain", str(a), str(b), "--size", "9", "--out", str(tmp_path / "c.cube")
    )
    assert code == 0 and cube.read_cube(tmp_path / "c.cube").size == 9
    with pytest.raises(SystemExit):
        cli.main(["blend", str(a), str(b), "--weight", "2", "--out", "x.cube"])


def test_palette_text_and_json(photos, capsys):
    d, _ = photos
    code, out, _ = run(capsys, "palette", str(d / "portrait.jpg"), "--colors", "4")
    assert code == 0 and "harmony" in out and out.count("#") >= 4
    code, out, _ = run(capsys, "palette", str(d), "--colors", "3", "--json")
    data = json.loads(out)
    assert len(data["colors"]) == 3


def test_preview_writes_html(tmp_path, photos, capsys):
    d, _ = photos
    lut = tmp_path / "p.cube"
    cli.main(["preset", "warm-portra", "--size", "9", "--out", str(lut)])
    out_html = tmp_path / "prev.html"
    code, _, _ = run(
        capsys, "preview", "--lut", str(lut), "--input", str(d), "--out", str(out_html)
    )
    assert code == 0 and "data:image/" in out_html.read_text()


def test_missing_file_is_clean_error(tmp_path, capsys):
    code, _, err = run(capsys, "inspect", str(tmp_path / "nope.cube"))
    assert code == 1 and "tonecraft: error" in err


def test_malformed_cube_is_clean_error(tmp_path, capsys):
    p = tmp_path / "broken.cube"
    p.write_text("LUT_3D_SIZE 2\n0 0 0\n")
    code, _, err = run(capsys, "inspect", str(p))
    assert code == 1 and "error" in err
