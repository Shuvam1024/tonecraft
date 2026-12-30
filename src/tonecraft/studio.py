"""tonecraft Color Studio: a local, zero-dependency browser app for grading photos.

``tonecraft studio`` starts a small stdlib :mod:`http.server` on localhost that serves a
single-page darkroom UI (:mod:`tonecraft.studio_ui`) and a JSON API. Photos never leave
the machine. Grading runs on a <=1280 px preview for instant feedback; downloads re-render
the full-resolution original with exactly the same :class:`~tonecraft.recipe.Recipe`.

API (all JSON unless noted):

* ``GET  /api/health``                  -> version
* ``GET  /api/looks``                   -> curated looks and mixer bands
* ``POST /api/upload``  {image, kind, session?} -> session, preview, scene analysis
* ``POST /api/auto``    {session, strength?}     -> calibration audit
* ``POST /api/suggest`` {session}                -> ranked looks with thumbnails
* ``POST /api/render``  {session, settings}      -> graded preview
* ``POST /api/export``  {session, settings, format: jpeg|png|cube} -> file download
"""

from __future__ import annotations

import base64
import json
import threading
import time
import uuid
import webbrowser
from collections import OrderedDict
from dataclasses import dataclass, field
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import numpy as np
from numpy.typing import NDArray

from . import __version__
from .calibrate import CalibrationParams, apply_calibration, estimate_calibration
from .cube import format_cube
from .imageio import decode_image, downscale, encode_image
from .looks import LOOKS
from .mixer import BAND_NAMES, Mix
from .recipe import Recipe, guarded_match_strength, learn_match
from .scene import analyze_scene, recommend_looks

PREVIEW_SIDE = 1280
THUMB_SIDE = 220
PREVIEW_LATTICE = 25
MAX_ORIGINAL_SIDE = 8192
MAX_BODY_BYTES = 80 * 1024 * 1024
MAX_SESSIONS = 12

FloatImage = NDArray[np.float32]


class ApiError(Exception):
    def __init__(self, status: HTTPStatus, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.message = message


@dataclass
class Session:
    original: FloatImage
    preview: FloatImage
    name: str = "photo"
    reference: FloatImage | None = None
    auto: CalibrationParams | None = None
    auto_report: list[str] = field(default_factory=list)
    match: Any = None  # Lut3D learned from the reference
    created: float = field(default_factory=time.time)


class SessionStore:
    """Thread-safe, bounded (LRU) in-memory session store."""

    def __init__(self, capacity: int = MAX_SESSIONS) -> None:
        self._items: OrderedDict[str, Session] = OrderedDict()
        self._lock = threading.Lock()
        self.capacity = capacity

    def add(self, session: Session) -> str:
        sid = uuid.uuid4().hex[:16]
        with self._lock:
            self._items[sid] = session
            while len(self._items) > self.capacity:
                self._items.popitem(last=False)
        return sid

    def get(self, sid: object) -> Session:
        with self._lock:
            if not isinstance(sid, str) or sid not in self._items:
                raise ApiError(HTTPStatus.NOT_FOUND, "unknown or expired session; upload again")
            self._items.move_to_end(sid)
            return self._items[sid]

    def __len__(self) -> int:
        return len(self._items)


# ------------------------------------------------------------------------------ helpers


def data_uri(image: NDArray[np.floating], quality: int = 88) -> str:
    return (
        "data:image/jpeg;base64," + base64.b64encode(encode_image(image, "jpeg", quality)).decode()
    )


def decode_payload_image(value: object) -> FloatImage:
    if not isinstance(value, str) or not value:
        raise ApiError(HTTPStatus.BAD_REQUEST, "'image' must be a base64 string or data URI")
    b64 = value.split(",", 1)[1] if value.startswith("data:") else value
    try:
        raw = base64.b64decode(b64, validate=False)
        return decode_image(raw)
    except (ValueError, TypeError) as exc:
        raise ApiError(HTTPStatus.BAD_REQUEST, f"could not decode image: {exc}") from exc


def recipe_from_settings(session: Session, settings: dict[str, Any] | None) -> Recipe:
    """Translate UI settings into a :class:`Recipe` (validated)."""
    s = settings or {}
    if not isinstance(s, dict):
        raise ApiError(HTTPStatus.BAD_REQUEST, "'settings' must be an object")
    look = s.get("look") or None
    blend_look = s.get("blend_look") or None
    for name in (look, blend_look):
        if name is not None and name not in LOOKS:
            raise ApiError(HTTPStatus.BAD_REQUEST, f"unknown look {name!r}")
    try:
        mix = Mix.from_dict(s.get("mix"))
        auto = None
        if s.get("auto"):
            if session.auto is None:
                compute_auto(session)
            assert session.auto is not None
            auto = session.auto.scaled(float(s.get("auto_strength", 1.0)))
        use_match = bool(s.get("match")) and session.match is not None
        match_strength = float(s.get("match_strength", 1.0))
        if use_match and session.match is not None:
            basis = (
                apply_calibration(session.preview, auto) if auto is not None else session.preview
            )
            match_strength = guarded_match_strength(basis, session.match, match_strength)
        return Recipe(
            auto=auto,
            match=session.match if use_match else None,
            match_strength=match_strength,
            look=look,
            look_strength=float(s.get("look_strength", 1.0)),
            blend_look=blend_look,
            blend_weight=float(s.get("blend_weight", 0.5)),
            mix=mix,
        )
    except (TypeError, ValueError) as exc:
        raise ApiError(HTTPStatus.BAD_REQUEST, f"invalid settings: {exc}") from exc


def compute_auto(session: Session, strength: float = 1.0) -> None:
    params, _, report = estimate_calibration(session.preview, strength=strength)
    session.auto, session.auto_report = params, report


# ------------------------------------------------------------------------------ API


class StudioApp:
    """Request-independent API logic (easy to test without sockets)."""

    def __init__(self) -> None:
        self.sessions = SessionStore()

    def health(self) -> dict[str, Any]:
        return {"ok": True, "app": "tonecraft studio", "version": __version__}

    def looks(self) -> dict[str, Any]:
        return {
            "looks": [{"name": n, "description": lk.description} for n, lk in LOOKS.items()],
            "bands": list(BAND_NAMES),
        }

    def upload(self, body: dict[str, Any]) -> dict[str, Any]:
        img = decode_payload_image(body.get("image"))
        if max(img.shape[:2]) > MAX_ORIGINAL_SIDE:
            img = downscale(img, MAX_ORIGINAL_SIDE)
        kind = body.get("kind", "photo")
        if kind == "reference":
            session = self.sessions.get(body.get("session"))
            session.reference = downscale(img, 640)
            session.match = learn_match([session.preview], [session.reference], fast=True)
            return {
                "session": body["session"],
                "reference": data_uri(session.reference),
                "match": True,
            }
        if kind != "photo":
            raise ApiError(HTTPStatus.BAD_REQUEST, "'kind' must be 'photo' or 'reference'")
        preview = downscale(img, PREVIEW_SIDE)
        session = Session(original=img, preview=preview, name=str(body.get("name") or "photo"))
        sid = self.sessions.add(session)
        analysis = analyze_scene(preview)
        return {
            "session": sid,
            "width": int(img.shape[1]),
            "height": int(img.shape[0]),
            "preview": data_uri(preview),
            "analysis": analysis.to_dict(),
        }

    def auto(self, body: dict[str, Any]) -> dict[str, Any]:
        session = self.sessions.get(body.get("session"))
        compute_auto(session, float(body.get("strength", 1.0)))
        assert session.auto is not None
        recipe = Recipe(auto=session.auto)
        return {
            "params": session.auto.to_dict(),
            "report": session.auto_report,
            "preview": data_uri(recipe.render(session.preview)),
        }

    def suggest(self, body: dict[str, Any]) -> dict[str, Any]:
        session = self.sessions.get(body.get("session"))
        base = session.preview
        if body.get("auto"):
            if session.auto is None:
                compute_auto(session)
            base = Recipe(auto=session.auto).render(base).astype(np.float32)
        thumb = downscale(base, THUMB_SIDE)
        recs = recommend_looks(base)
        return {
            "recommendations": [
                {**r.to_dict(), "thumb": data_uri(Recipe(look=r.look).render(thumb), 80)}
                for r in recs
            ]
        }

    def render(self, body: dict[str, Any]) -> dict[str, Any]:
        session = self.sessions.get(body.get("session"))
        recipe = recipe_from_settings(session, body.get("settings"))
        t0 = time.perf_counter()
        out = recipe.render(session.preview, lattice_size=PREVIEW_LATTICE)
        return {
            "preview": data_uri(out),
            "steps": recipe.describe(),
            "ms": round(1000 * (time.perf_counter() - t0), 1),
        }

    def export(self, body: dict[str, Any]) -> tuple[bytes, str, str]:
        session = self.sessions.get(body.get("session"))
        recipe = recipe_from_settings(session, body.get("settings"))
        fmt = str(body.get("format", "jpeg")).lower()
        stem = session.name.rsplit(".", 1)[0] or "photo"
        if fmt == "cube":
            lut = recipe.to_lut(33, title=f"tonecraft {stem}")
            note = ("tonecraft studio export; local contrast is spatial and not included",)
            return (
                format_cube(lut, note).encode(),
                "text/plain; charset=utf-8",
                f"{stem}_tonecraft.cube",
            )
        if fmt in {"jpg", "jpeg", "png"}:
            data = encode_image(recipe.render(session.original), fmt, 95)
            ext = "png" if fmt == "png" else "jpg"
            mime = "image/png" if fmt == "png" else "image/jpeg"
            return data, mime, f"{stem}_tonecraft.{ext}"
        raise ApiError(HTTPStatus.BAD_REQUEST, "'format' must be jpeg, png or cube")


# ------------------------------------------------------------------------------ HTTP


def make_handler(app: StudioApp) -> type[BaseHTTPRequestHandler]:
    from .studio_ui import STUDIO_HTML

    class Handler(BaseHTTPRequestHandler):
        server_version = f"tonecraft-studio/{__version__}"

        def log_message(self, format: str, *args: Any) -> None:  # quiet by default
            return

        def _send(
            self, status: int, body: bytes, ctype: str, extra: dict[str, str] | None = None
        ) -> None:
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            for k, v in (extra or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def _json(self, status: int, obj: Any) -> None:
            self._send(status, json.dumps(obj).encode(), "application/json")

        def do_GET(self) -> None:
            path = self.path.split("?", 1)[0]
            if path in {"/", "/index.html"}:
                self._send(200, STUDIO_HTML.encode(), "text/html; charset=utf-8")
            elif path == "/api/health":
                self._json(200, app.health())
            elif path == "/api/looks":
                self._json(200, app.looks())
            else:
                self._json(404, {"error": "not found"})

        def do_POST(self) -> None:
            path = self.path.split("?", 1)[0]
            routes = {
                "/api/upload": app.upload,
                "/api/auto": app.auto,
                "/api/suggest": app.suggest,
                "/api/render": app.render,
            }
            try:
                length = int(self.headers.get("Content-Length") or 0)
                if length > MAX_BODY_BYTES:
                    raise ApiError(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, "request too large")
                raw = self.rfile.read(length) if length else b"{}"
                try:
                    body = json.loads(raw or b"{}")
                except json.JSONDecodeError as exc:
                    raise ApiError(HTTPStatus.BAD_REQUEST, f"invalid JSON: {exc}") from exc
                if not isinstance(body, dict):
                    raise ApiError(HTTPStatus.BAD_REQUEST, "request body must be a JSON object")
                if path == "/api/export":
                    data, mime, filename = app.export(body)
                    self._send(
                        200,
                        data,
                        mime,
                        {"Content-Disposition": f'attachment; filename="{filename}"'},
                    )
                elif path in routes:
                    self._json(200, routes[path](body))
                else:
                    raise ApiError(HTTPStatus.NOT_FOUND, "not found")
            except ApiError as exc:
                self._json(int(exc.status), {"error": exc.message})
            except Exception as exc:  # pragma: no cover - defensive
                self._json(500, {"error": f"internal error: {exc}"})

    return Handler


def make_server(host: str = "127.0.0.1", port: int = 8765) -> ThreadingHTTPServer:
    """Create (but do not start) the studio server; ``port=0`` picks a free port."""
    server = ThreadingHTTPServer((host, port), make_handler(StudioApp()))
    server.daemon_threads = True
    return server


def serve(
    host: str = "127.0.0.1", port: int = 8765, open_browser: bool = True
) -> None:  # pragma: no cover
    server = make_server(host, port)
    url = f"http://{host}:{server.server_address[1]}/"
    print(f"tonecraft studio running at {url}  (Ctrl+C to stop)")
    if open_browser:
        threading.Timer(0.5, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped")
    finally:
        server.server_close()
