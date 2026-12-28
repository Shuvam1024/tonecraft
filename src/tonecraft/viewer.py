"""Self-contained interactive before/after HTML viewer."""

from __future__ import annotations

import base64
import html
import io
import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from PIL import Image

from .color import COLORCHECKER_NAMES, COLORCHECKER_SRGB, delta_e_2000_srgb
from .cube import Interp, Lut3D, apply, apply_image
from .imageio import downscale, to_uint8
from .inspect import LutReport, inspect_lut

#: Longest side of images embedded in the viewer.
VIEWER_SIDE = 1400


@dataclass
class ViewerEntry:
    """One switchable before/after pair in the viewer."""

    name: str
    before: NDArray[np.floating]
    after: NDArray[np.floating]
    description: str = ""
    report: LutReport | None = None
    swatch_after: NDArray[np.floating] | None = None
    extra: dict[str, Any] = field(default_factory=dict)


def make_entry(
    name: str,
    image: NDArray[np.floating],
    lut: Lut3D,
    description: str = "",
    interp: Interp = "tetrahedral",
) -> ViewerEntry:
    """Grade ``image`` with ``lut`` and bundle it with the LUT's inspection report."""
    small = downscale(image, VIEWER_SIDE)
    return ViewerEntry(
        name=name,
        before=small,
        after=apply_image(lut, small, interp=interp),
        description=description,
        report=inspect_lut(lut),
        swatch_after=np.clip(apply(lut, COLORCHECKER_SRGB, interp=interp), 0.0, 1.0),
    )


def make_pair_entry(
    name: str,
    before: NDArray[np.floating],
    after: NDArray[np.floating],
    description: str = "",
    extra: dict[str, Any] | None = None,
) -> ViewerEntry:
    """A before/after pair produced by any operation (auto, match-shoot, recipes...)."""
    return ViewerEntry(
        name=name,
        before=downscale(before, VIEWER_SIDE),
        after=downscale(after, VIEWER_SIDE),
        description=description,
        extra=dict(extra or {}),
    )


def _data_uri(img: NDArray[np.floating], quality: int = 90) -> str:
    buf = io.BytesIO()
    Image.fromarray(to_uint8(img), mode="RGB").save(buf, format="JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _entry_payload(e: ViewerEntry) -> dict[str, Any]:
    metrics: dict[str, Any] = {}
    if e.report is not None:
        r = e.report
        metrics = {
            "Verdict": r.verdict,
            "Banding risk": f"{r.banding_risk:.1f} / 100",
            "Curvature RMS": f"{r.curvature_rms:.2f}",
            "Gray-ramp reversals": str(r.gray_reversals),
            "Clipped nodes": f"{100 * r.clipped_fraction:.2f} %",
            "ColorChecker \u0394E00 mean / max": f"{r.colorchecker_de_mean:.2f} / {r.colorchecker_de_max:.2f}",
            "Skin \u0394E00 mean / max": f"{r.skin_de_mean:.2f} / {r.skin_de_max:.2f}",
        }
        for band, t in r.split_toning.items():
            metrics[f"{band.capitalize()} tint"] = f"{t.hue_deg:.0f}\u00b0, C {t.chroma:.3f}"
    metrics.update({k: str(v) for k, v in e.extra.items()})
    swatches = []
    if e.swatch_after is not None:
        de = delta_e_2000_srgb(COLORCHECKER_SRGB, e.swatch_after)
        for i, name in enumerate(COLORCHECKER_NAMES):
            swatches.append(
                {
                    "name": name,
                    "before": [float(v) for v in COLORCHECKER_SRGB[i]],
                    "after": [float(v) for v in e.swatch_after[i]],
                    "de": round(float(de[i]), 2),
                }
            )
    return {
        "name": e.name,
        "description": e.description,
        "before": _data_uri(e.before),
        "after": _data_uri(e.after),
        "metrics": metrics,
        "swatches": swatches,
    }


_TEMPLATE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__</title>
<style>
  :root { --bg:#0e1014; --panel:#171a21; --line:#2a2f3a; --text:#e8e6e3; --muted:#9aa0aa;
          --accent:#f0a35e; --accent2:#4fc1c9; }
  * { box-sizing: border-box; }
  body { margin:0; background:var(--bg); color:var(--text);
         font:15px/1.5 -apple-system, "Segoe UI", Inter, Roboto, sans-serif; }
  header { padding:22px 28px 6px; }
  h1 { margin:0; font-size:22px; letter-spacing:.3px; }
  h1 span { color:var(--accent); }
  .sub { color:var(--muted); margin-top:2px; }
  .tabs { display:flex; flex-wrap:wrap; gap:8px; padding:12px 28px; }
  .tab { background:var(--panel); color:var(--text); border:1px solid var(--line); border-radius:999px;
         padding:6px 14px; cursor:pointer; font:inherit; }
  .tab[aria-selected="true"] { border-color:var(--accent); color:var(--accent); }
  main { display:grid; grid-template-columns:minmax(0,1fr) 340px; gap:20px; padding:8px 28px 28px; }
  @media (max-width: 980px) { main { grid-template-columns:1fr; } }
  .stage { position:relative; overflow:hidden; border-radius:12px; border:1px solid var(--line);
           user-select:none; touch-action:none; cursor:ew-resize; background:#000; }
  .stage img { display:block; width:100%; height:auto; pointer-events:none; }
  .stage .after { position:absolute; inset:0; clip-path:inset(0 0 0 50%); }
  .handle { position:absolute; top:0; bottom:0; left:50%; width:2px; margin-left:-1px; background:#fff;
            box-shadow:0 0 8px rgba(0,0,0,.6); }
  .knob { position:absolute; top:50%; left:50%; width:38px; height:38px; margin:-19px 0 0 -19px;
          border-radius:50%; background:rgba(14,16,20,.75); border:2px solid #fff; display:grid;
          place-items:center; font-size:14px; color:#fff; outline:none; }
  .knob:focus-visible { box-shadow:0 0 0 3px var(--accent); }
  .tag { position:absolute; top:12px; padding:3px 10px; border-radius:6px; background:rgba(0,0,0,.55);
         font-size:12px; letter-spacing:.5px; text-transform:uppercase; }
  .tag.l { left:12px; } .tag.r { right:12px; }
  .controls { display:flex; align-items:center; gap:14px; margin:14px 2px; color:var(--muted); }
  input[type=range] { accent-color:var(--accent); flex:1; }
  .panel { background:var(--panel); border:1px solid var(--line); border-radius:12px; padding:16px; }
  .panel h2 { margin:0 0 10px; font-size:14px; color:var(--muted); text-transform:uppercase;
              letter-spacing:.8px; font-weight:600; }
  table { width:100%; border-collapse:collapse; font-size:13.5px; }
  td { padding:5px 0; border-bottom:1px solid var(--line); vertical-align:top; }
  td:last-child { text-align:right; font-variant-numeric:tabular-nums; }
  .verdict-healthy { color:#7fd18b; } .verdict-caution { color:#f0c75e; } .verdict-risky { color:#ef6f6c; }
  .swatches { display:grid; grid-template-columns:repeat(6, 1fr); gap:6px; margin-top:4px; }
  .sw { border-radius:6px; overflow:hidden; border:1px solid var(--line); }
  .sw .c { display:flex; height:34px; } .sw .c div { flex:1; }
  .sw .d { font-size:11px; text-align:center; color:var(--muted); padding:2px 0; background:#11141a; }
  .desc { color:var(--muted); margin:0 0 12px; }
  footer { color:var(--muted); font-size:12.5px; padding:0 28px 24px; }
</style>
</head>
<body>
<header>
  <h1><span>tonecraft</span> \u00b7 __TITLE__</h1>
  <div class="sub">Drag the split line (or focus it and use the arrow keys). Strength blends the grade with the original, like layer opacity.</div>
</header>
<nav class="tabs" role="tablist" id="tabs"></nav>
<main>
  <section>
    <div class="stage" id="stage">
      <img id="before" alt="before">
      <img id="after" class="after" alt="after">
      <div class="handle" id="handle"><div class="knob" id="knob" tabindex="0" role="slider"
        aria-label="before/after split" aria-valuemin="0" aria-valuemax="100" aria-valuenow="50">\u2194</div></div>
      <div class="tag l">Before</div><div class="tag r" id="afterTag">After</div>
    </div>
    <div class="controls">
      <label for="strength">Strength</label>
      <input id="strength" type="range" min="0" max="100" value="100">
      <span id="strengthVal">100%</span>
    </div>
    <div class="panel">
      <h2>ColorChecker 24 \u00b7 before | after \u00b7 \u0394E00</h2>
      <div class="swatches" id="swatches"></div>
    </div>
  </section>
  <aside class="panel">
    <h2 id="lookName">Look</h2>
    <p class="desc" id="desc"></p>
    <table id="metrics"></table>
  </aside>
</main>
<footer>Generated by tonecraft \u00b7 self-contained file, no network access needed.</footer>
<script>
const DATA = __DATA__;
const $ = (id) => document.getElementById(id);
let current = 0, split = 50, strength = 1;
function rgb(c) { return "rgb(" + c.map(v => Math.round(Math.max(0, Math.min(1, v)) * 255)).join(",") + ")"; }
function mix(a, b, t) { return a.map((v, i) => v + t * (b[i] - v)); }
function setSplit(p) {
  split = Math.max(0, Math.min(100, p));
  $("after").style.clipPath = "inset(0 0 0 " + split + "%)";
  $("handle").style.left = split + "%";
  $("knob").setAttribute("aria-valuenow", Math.round(split));
}
function renderSwatches() {
  const e = DATA.entries[current];
  $("swatches").innerHTML = e.swatches.map(s =>
    '<div class="sw" title="' + s.name + '"><div class="c"><div style="background:' + rgb(s.before) +
    '"></div><div style="background:' + rgb(mix(s.before, s.after, strength)) + '"></div></div>' +
    '<div class="d">' + s.de.toFixed(1) + '</div></div>').join("");
}
function show(i) {
  current = i;
  const e = DATA.entries[i];
  $("before").src = e.before; $("after").src = e.after;
  $("lookName").textContent = e.name; $("desc").textContent = e.description;
  $("afterTag").textContent = e.name;
  $("metrics").innerHTML = Object.entries(e.metrics).map(([k, v]) => {
    const cls = k === "Verdict" ? ' class="verdict-' + v + '"' : "";
    return "<tr><td>" + k + "</td><td" + cls + ">" + v + "</td></tr>";
  }).join("");
  document.querySelectorAll(".tab").forEach((t, j) => t.setAttribute("aria-selected", j === i));
  renderSwatches();
}
DATA.entries.forEach((e, i) => {
  const b = document.createElement("button");
  b.className = "tab"; b.role = "tab"; b.textContent = e.name; b.onclick = () => show(i);
  $("tabs").appendChild(b);
});
const stage = $("stage");
let dragging = false;
function fromEvent(ev) { const r = stage.getBoundingClientRect(); setSplit((ev.clientX - r.left) / r.width * 100); }
stage.addEventListener("pointerdown", ev => { dragging = true; stage.setPointerCapture(ev.pointerId); fromEvent(ev); });
stage.addEventListener("pointermove", ev => { if (dragging) fromEvent(ev); });
stage.addEventListener("pointerup", () => { dragging = false; });
$("knob").addEventListener("keydown", ev => {
  if (ev.key === "ArrowLeft") { setSplit(split - 2); ev.preventDefault(); }
  if (ev.key === "ArrowRight") { setSplit(split + 2); ev.preventDefault(); }
});
$("strength").addEventListener("input", ev => {
  strength = ev.target.value / 100;
  $("after").style.opacity = strength;
  $("strengthVal").textContent = ev.target.value + "%";
  renderSwatches();
});
setSplit(50); show(0);
</script>
</body>
</html>
"""


def render_viewer(entries: list[ViewerEntry], title: str = "before / after") -> str:
    """Render the viewer HTML for one or more entries."""
    if not entries:
        raise ValueError("at least one entry is required")
    payload = {"entries": [_entry_payload(e) for e in entries]}
    data = json.dumps(payload).replace("</", "<\\/")
    return _TEMPLATE.replace("__TITLE__", html.escape(title)).replace("__DATA__", data)


def write_viewer(
    entries: list[ViewerEntry], path: str | os.PathLike[str], title: str = "before / after"
) -> Path:
    """Write a self-contained viewer HTML file and return its path."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(render_viewer(entries, title), encoding="utf-8")
    return p
