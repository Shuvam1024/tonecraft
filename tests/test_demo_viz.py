from __future__ import annotations

import json

import pytest

from tonecraft import cli, viz
from tonecraft.demo import run_demo
from tonecraft.looks import LOOKS


def test_quick_demo_without_figures(tmp_path):
    s = run_demo(tmp_path / "d", quick=True, figures=False)
    out = tmp_path / "d"
    assert (out / "viewer.html").exists()
    for sub in ("auto", "shoot/matched", "looks", "mix", "match"):
        assert any((out / sub).iterdir()), sub
    assert len(list((out / "luts").glob("*.cube"))) == len(LOOKS) + 1
    assert set(s["suggested"]) == {"portrait", "landscape", "neon"}
    assert s["suggested"]["portrait"] == "warm-portra"
    for name in ("auto", "shoot", "suggestions"):
        json.loads((out / "reports" / f"{name}.json").read_text())
    assert json.loads((out / "summary.json").read_text())["photos"] == s["photos"]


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
        "auto_calibrate.png",
        "shoot_consistency.png",
        "look_recommender.png",
        "before_after_grades.png",
        "lut_diagnostics_dashboard.png",
        "interpolation_and_fit_benchmark.png",
    ):
        p = tmp_path / name
        assert p.exists() and p.stat().st_size > 20_000, name
    assert bench["auto"]["de_after_mean"] < bench["auto"]["de_before_mean"]
    assert bench["shoot"]["portrait"]["de_after"] < bench["shoot"]["portrait"]["de_before"]
    assert bench["skin"]["protected_mean"] <= bench["skin"]["unprotected_mean"]
