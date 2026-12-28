from __future__ import annotations

import base64
import json
import threading
import urllib.error
import urllib.request

import pytest

from tonecraft import samples
from tonecraft.cube import parse_cube
from tonecraft.imageio import decode_image, encode_image
from tonecraft.studio import ApiError, Session, SessionStore, StudioApp, make_server


def b64(img, fmt="jpeg"):
    return "data:image/jpeg;base64," + base64.b64encode(encode_image(img, fmt)).decode()


@pytest.fixture(scope="module")
def server():
    srv = make_server("127.0.0.1", 0)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()
    srv.server_close()


def call(base, path, body=None, raw=None):
    data = raw if raw is not None else (json.dumps(body).encode() if body is not None else None)
    req = urllib.request.Request(
        base + path, data=data, method="POST" if data is not None else "GET"
    )
    req.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            return r.status, dict(r.headers), r.read()
    except urllib.error.HTTPError as e:
        return e.code, dict(e.headers), e.read()


@pytest.fixture(scope="module")
def session(server):
    photo = samples.portrait(180, 270, seed=1)
    status, _, body = call(
        server, "/api/upload", {"image": b64(photo), "kind": "photo", "name": "me.jpg"}
    )
    assert status == 200
    return json.loads(body)


def test_index_and_health(server):
    status, headers, body = call(server, "/")
    assert status == 200 and headers["Content-Type"].startswith("text/html")
    html = body.decode()
    assert "Auto-Calibrate" in html and "Export .cube" in html
    assert "http://" not in html and "https://" not in html  # no external assets
    status, _, body = call(server, "/api/health")
    assert json.loads(body)["ok"] is True


def test_looks_endpoint(server):
    data = json.loads(call(server, "/api/looks")[2])
    assert len(data["looks"]) >= 6 and "skin" in data["bands"]


def test_upload_returns_preview_and_analysis(session):
    assert session["width"] == 270 and session["height"] == 180
    assert session["preview"].startswith("data:image/jpeg;base64,")
    assert session["analysis"]["portrait"] > 0.5


def test_auto_endpoint(server, session):
    status, _, body = call(server, "/api/auto", {"session": session["session"]})
    data = json.loads(body)
    assert status == 200 and data["report"] and "wb_gains" in data["params"]


def test_suggest_endpoint(server, session):
    data = json.loads(call(server, "/api/suggest", {"session": session["session"]})[2])
    recs = data["recommendations"]
    assert recs[0]["look"] == "warm-portra"
    assert all(r["thumb"].startswith("data:image/jpeg") for r in recs)


def test_render_endpoint_changes_pixels(server, session):
    settings = {
        "auto": True,
        "look": "moody-cinema",
        "look_strength": 0.8,
        "blend_look": "silver-mono",
        "blend_weight": 0.3,
        "mix": {
            "warmth": 0.3,
            "bands": {"blues": {"hue": -10, "chroma": 1.2, "lightness": 0}},
            "split": {"shadow_hue": 220, "shadow_amount": 0.4},
        },
    }
    status, _, body = call(
        server, "/api/render", {"session": session["session"], "settings": settings}
    )
    data = json.loads(body)
    assert status == 200
    graded = decode_image(base64.b64decode(data["preview"].split(",", 1)[1]))
    original = decode_image(base64.b64decode(session["preview"].split(",", 1)[1]))
    assert abs(graded - original).mean() > 0.02
    assert "auto calibration" in data["steps"]


def test_reference_match(server, session):
    ref = samples.reference("teal-orange", 120, 180)
    status, _, body = call(
        server,
        "/api/upload",
        {"image": b64(ref), "kind": "reference", "session": session["session"]},
    )
    assert status == 200 and json.loads(body)["match"] is True
    status, _, body = call(
        server, "/api/render", {"session": session["session"], "settings": {"match": True}}
    )
    assert "reference match" in json.loads(body)["steps"][0]


@pytest.mark.parametrize("fmt", ["jpeg", "png", "cube"])
def test_export(server, session, fmt):
    status, headers, body = call(
        server,
        "/api/export",
        {"session": session["session"], "settings": {"look": "warm-portra"}, "format": fmt},
    )
    assert status == 200
    assert "attachment" in headers["Content-Disposition"]
    if fmt == "cube":
        assert parse_cube(body.decode()).size == 33
    else:
        assert decode_image(body).shape == (180, 270, 3)  # full resolution


def test_errors(server, session):
    assert call(server, "/api/render", {"session": "nope"})[0] == 404
    assert call(server, "/api/nothing", {})[0] == 404
    assert call(server, "/missing")[0] == 404
    assert call(server, "/api/render", raw=b"{not json")[0] == 400
    assert call(server, "/api/render", raw=b"[1, 2]")[0] == 400
    assert call(server, "/api/upload", {"image": "not-an-image"})[0] == 400
    bad = {"session": session["session"], "settings": {"look": "kodachrome"}}
    assert call(server, "/api/render", bad)[0] == 400
    bad = {"session": session["session"], "settings": {}, "format": "gif"}
    assert call(server, "/api/export", bad)[0] == 400
    assert (
        call(server, "/api/upload", {"image": b64(samples.landscape(20, 30)), "kind": "x"})[0]
        == 400
    )


def test_session_store_is_bounded():
    img = samples.landscape(10, 10)
    store = SessionStore(capacity=2)
    ids = [store.add(Session(original=img, preview=img)) for _ in range(3)]
    assert len(store) == 2
    with pytest.raises(ApiError):
        store.get(ids[0])
    assert store.get(ids[2]).preview is img


def test_app_without_sockets():
    app = StudioApp()
    up = app.upload({"image": b64(samples.landscape(60, 90, seed=1))})
    out = app.render({"session": up["session"], "settings": {"mix": {"exposure": 0.5}}})
    assert out["preview"].startswith("data:image/jpeg")
    data, mime, name = app.export({"session": up["session"], "settings": {}, "format": "png"})
    assert mime == "image/png" and name.endswith(".png") and data[:4] == b"\x89PNG"
