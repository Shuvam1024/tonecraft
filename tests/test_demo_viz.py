from __future__ import annotations

import json

import pytest

from tonecraft import cli, viz
from tonecraft.demo import run_demo


def test_quick_demo_without_figures(tmp_path):
    s = run_demo(tmp_path / "d", quick=True, figures=False)
    out = tmp_path / "d"
    assert (out / "viewer.html").exists()
    assert s["luts"] == 5
    assert len(list((out / "luts").glob("*.cube"))) == 5
    assert len(list((out / "graded").rglob("*.jpg"))) == 5 * 4
    assert json.loads((out / "summary.json").read_text())["luts"] == 5
    assert set(s["verdicts"]) == set(json.loads((out / "reports" / "all.json").read_text()))
    assert s["extraction"]["swd_after"] < s["extraction"]["swd_before"]
    assert len(s["reference_palette"]) == 6


def test_cli_demo_no_figures(tmp_path, capsys):
    assert cli.main(["demo", "--quick", "--no-figures", "--out", str(tmp_path / "x")]) == 0
    assert "demo written" in capsys.readouterr().out


def test_interpolation_benchmark_shapes():
    r = viz.interpolation_benchmark((9, 17))
    assert "ramp_tint" in r and set(r["ramp_tint"]) == {"trilinear", "tetrahedral"}


@pytest.mark.slow
def test_quick_figures(tmp_path):
    bench = viz.make_all_figures(tmp_path, quick=True)
    for name in (
        "before_after_grades.png",
        "lut_diagnostics_dashboard.png",
        "interpolation_and_fit_benchmark.png",
    ):
        p = tmp_path / name
        assert p.exists() and p.stat().st_size > 20_000
    assert bench["speed"]["apply_tetrahedral_mps"] > 0
    assert bench["skin"]["protected_mean"] <= bench["skin"]["unprotected_mean"]
