from __future__ import annotations

import json
import re

import numpy as np
import pytest

from tonecraft import cube, presets, samples, viewer


@pytest.fixture(scope="module")
def entry():
    img = samples.portrait(90, 120, seed=1)
    return viewer.make_entry("warm / portrait", img, presets.preset_lut("warm-portra", 17), "desc")


def _payload(html: str) -> dict:
    m = re.search(r"(\{\"entries\".*?\})\s*;", html, re.S)
    assert m, "embedded payload not found"
    return json.loads(m.group(1).replace("<\\/", "</"))


def test_make_entry_grades_and_reports(entry):
    assert entry.before.shape == entry.after.shape
    assert not np.allclose(entry.before, entry.after)
    assert entry.report is not None
    assert entry.description == "desc"


def test_identity_entry_is_unchanged():
    img = samples.landscape(60, 90, seed=2)
    e = viewer.make_entry("id", img, cube.identity(17))
    assert np.abs(e.before - e.after).max() < 1e-4


def test_make_entry_downscales_large_images():
    big = np.random.default_rng(0).random((200, 4000, 3)).astype(np.float32)
    e = viewer.make_entry("big", big, cube.identity(5))
    assert max(e.before.shape[:2]) <= viewer.VIEWER_SIDE


def test_render_is_self_contained(entry):
    html = viewer.render_viewer([entry, entry], title="<looks & co>")
    assert html.lstrip().lower().startswith("<!doctype html")
    assert "&lt;looks &amp; co&gt;" in html
    assert "__DATA__" not in html and "__TITLE__" not in html
    assert "data:image/" in html
    assert "http://" not in html and "https://" not in html  # fully offline
    assert html.count("warm / portrait") >= 2


def test_payload_escapes_script_close():
    img = samples.neon(40, 60, seed=3)
    e = viewer.make_entry("</script><b>x", img, cube.identity(5))
    html = viewer.render_viewer([e])
    assert "</script><b>x" not in html


def test_render_requires_entries():
    with pytest.raises(ValueError):
        viewer.render_viewer([])


def test_write_viewer_creates_parents(tmp_path, entry):
    p = viewer.write_viewer([entry], tmp_path / "a" / "b" / "v.html")
    assert p.exists() and p.stat().st_size > 1000
