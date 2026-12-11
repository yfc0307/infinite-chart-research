"""Local-only player server with bounded chart-generator sessions."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import hashlib
from pathlib import Path
import secrets
import threading
import time
from urllib.parse import urlsplit

from .core import Config, Generator
from .music import backbone_audit, ProceduralArranger

ROOT = Path(__file__).resolve().parents[2]


def load_profile(path: Path | None = None) -> dict:
    if path is not None and not path.is_file():
        raise FileNotFoundError(f"Requested profile does not exist: {path}")
    path = path or ROOT / "data/tsfm_profile.json"
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    return {}


def resolve_generator_factory(checkpoint: Path | None = None, heuristic: bool = False):
    """Use an explicitly selected checkpoint or a previously validated deployment."""
    if heuristic:
        if checkpoint is not None:
            raise ValueError("Choose a checkpoint or the heuristic generator")
        return Generator
    deployment = ROOT / "artifacts/chart_training/active_model.json"
    if checkpoint is None and deployment.is_file():
        metadata = json.loads(deployment.read_text(encoding="utf-8"))
        checkpoint = ROOT / metadata["checkpoint"]
        if not checkpoint.is_file() or hashlib.sha256(checkpoint.read_bytes()).hexdigest() != metadata["sha256"]:
            raise ValueError("The activated chart checkpoint is missing or has changed")
    if checkpoint is None:
        return Generator
    from .learned import build_generator_factory
    return build_generator_factory(checkpoint)


def resolve_arranger_factory(checkpoint: Path | None = None, procedural: bool = False,
                             arrangement_policy: str = "model_only"):
    """Verify an independently activated music checkpoint before loading it."""
    if procedural:
        if checkpoint is not None:
            raise ValueError("Choose a music checkpoint or procedural music")
        return ProceduralArranger
    deployment = ROOT / "artifacts/music_training/active_model.json"
    if checkpoint is None and deployment.is_file():
        metadata = json.loads(deployment.read_text(encoding="utf-8"))
        checkpoint = ROOT / metadata["checkpoint"]
        if not checkpoint.is_file() or hashlib.sha256(checkpoint.read_bytes()).hexdigest() != metadata["sha256"]:
            raise ValueError("The activated music checkpoint is missing or has changed")
    if checkpoint is None:
        return ProceduralArranger
    from .learned_music import build_arranger_factory
    return build_arranger_factory(checkpoint, arrangement_policy=arrangement_policy)


@dataclass
class Session:
    generator: Generator
    arranger: object
    touched: float
    next_bar: int = 16
    cached_start: int | None = None
    cached_count: int | None = None
    cached_bars: list[dict] | None = None


class Sessions:
    def __init__(self, profile: dict, maximum: int = 8, generator_factory=Generator, arranger_factory=ProceduralArranger):
        self.profile = profile
        self.maximum = maximum
        self.generator_factory = generator_factory
        self.arranger_factory = arranger_factory
        self.items: dict[str, Session] = {}
        self.lock = threading.Lock()

    def create(self, seed: int, bpm: float, difficulty: float = 5.0,
               hold_mode: str = "rice_hybrid", game_mode: str = "normal", music_style: str = "auto") -> dict:
        if (isinstance(bpm, bool) or not isinstance(bpm, (int, float))
                or not 80 <= bpm <= 280 or bpm != int(bpm)):
            raise ValueError("Player tempo must be a whole number from 80 to 280 BPM")
        config = Config(seed=seed, bpm=bpm, difficulty=difficulty, hold_mode=hold_mode,
                        game_mode=game_mode, music_style=music_style)
        with self.lock:
            now = time.monotonic()
            self.items = {k: v for k, v in self.items.items() if now - v.touched < 3600}
            while len(self.items) >= self.maximum:
                oldest = min(self.items, key=lambda key: self.items[key].touched)
                del self.items[oldest]
            identity = secrets.token_hex(12)
            generator = self.generator_factory(config, self.profile)
            arranger = self.arranger_factory(config)
            self.items[identity] = Session(generator, arranger, now)
            bars = self._produce(generator, arranger, 16)
        return {"session_id": identity, "config": asdict(config), "bars": bars,
                "generator": getattr(generator, "provenance", {"backend": "heuristic", "is_trained": False}),
                "arranger": arranger.provenance,
                "profile_source": "TSFM training partition" if self.profile else "default heuristic settings"}

    @staticmethod
    def _produce(generator: Generator, arranger, count: int) -> list[dict]:
        bars = [arranger.arrange_bar(bar) for bar in generator.next_bars(count)]
        if not backbone_audit(bars)["passed"]:
            raise RuntimeError("Symbolic backbone validation failed")
        return bars

    def next(self, identity: str, count: int, start_bar: int) -> dict:
        if isinstance(count, bool) or not isinstance(count, int) or not 1 <= count <= 32:
            raise ValueError("count must be an integer from 1 to 32")
        if isinstance(start_bar, bool) or not isinstance(start_bar, int) or start_bar < 0:
            raise ValueError("start_bar must be a nonnegative integer")
        with self.lock:
            if identity not in self.items:
                raise ValueError("Session expired. Start a new session.")
            session = self.items[identity]
            if start_bar == session.cached_start and count == session.cached_count:
                bars = session.cached_bars
            elif start_bar == session.next_bar:
                bars = self._produce(session.generator, session.arranger, count)
                session.cached_start = start_bar
                session.cached_count = count
                session.cached_bars = bars
                session.next_bar += count
            else:
                raise ValueError(f"Unexpected start_bar. Expected {session.next_bar} or the previous request cursor.")
            session.touched = time.monotonic()
        return {"bars": bars, "start_bar": start_bar, "next_bar": start_bar + count}


def make_server(port: int = 8765, profile: dict | None = None, generator_factory=Generator,
                arranger_factory=ProceduralArranger) -> ThreadingHTTPServer:
    sessions = Sessions(load_profile() if profile is None else profile, generator_factory=generator_factory,
                        arranger_factory=arranger_factory)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            # Request paths carry no chart corpus data. Keep the console compact.
            if args and str(args[1] if len(args) > 1 else "").startswith("5"):
                super().log_message(format, *args)

        def _json(self, status: int, data: dict):
            payload = json.dumps(data, allow_nan=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(payload)

        def do_GET(self):
            route = urlsplit(self.path).path
            if route == "/api/health":
                self._json(200, {"status": "ok", "project": "Infinite-Chart", "version": "0.1.0"})
                return
            files = {"/": ("index.html", "text/html"), "/index.html": ("index.html", "text/html"),
                     "/app.js": ("app.js", "text/javascript"), "/style.css": ("style.css", "text/css"),
                     "/judgement.js": ("judgement.js", "text/javascript"),
                     "/play-feedback.js": ("play-feedback.js", "text/javascript"),
                     "/drum-synth.js": ("drum-synth.js", "text/javascript")}
            if route not in files:
                self._json(404, {"error": "Not found"})
                return
            name, mime = files[route]
            payload = (ROOT / "web" / name).read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", mime + "; charset=utf-8")
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            self.wfile.write(payload)

        def do_POST(self):
            try:
                origin = self.headers.get("Origin")
                if origin and urlsplit(origin).netloc != self.headers.get("Host"):
                    self._json(403, {"error": "Use the local player page for session requests"})
                    return
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 4096:
                    raise ValueError("Expected a small JSON request body")
                body = json.loads(self.rfile.read(length))
                if not isinstance(body, dict):
                    raise ValueError("Expected a JSON object")
                route = urlsplit(self.path).path
                if route == "/api/session":
                    seed = body.get("seed", 20261211)
                    bpm = body.get("bpm", 150)
                    difficulty = body.get("difficulty", 5.0)
                    hold_mode = body.get("hold_mode", "rice_hybrid")
                    game_mode = body.get("game_mode", "normal")
                    music_style = body.get("music_style", "auto")
                    if isinstance(seed, bool) or not isinstance(seed, int):
                        raise ValueError("seed must be an integer")
                    if isinstance(bpm, bool) or not isinstance(bpm, (int, float)):
                        raise ValueError("bpm must be numeric")
                    if isinstance(difficulty, bool) or not isinstance(difficulty, (int, float)):
                        raise ValueError("difficulty must be numeric")
                    self._json(200, sessions.create(seed, bpm, difficulty, hold_mode, game_mode, music_style))
                elif route == "/api/next":
                    self._json(200, sessions.next(str(body.get("session_id", "")), body.get("count", 8),
                                                 body.get("start_bar")))
                else:
                    self._json(404, {"error": "Not found"})
            except (ValueError, TypeError, json.JSONDecodeError) as error:
                self._json(400, {"error": str(error)})

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    server.daemon_threads = True
    return server


def serve(port: int = 8765, checkpoint: Path | None = None, heuristic: bool = False,
          music_checkpoint: Path | None = None, procedural_music: bool = False,
          arrangement_policy: str = "phrase_guided"):
    server = make_server(port, generator_factory=resolve_generator_factory(checkpoint, heuristic),
                         arranger_factory=resolve_arranger_factory(music_checkpoint, procedural_music, arrangement_policy))
    print(f"Infinite-Chart is ready at http://127.0.0.1:{server.server_port}", flush=True)
    print("D F J K play the four lanes. Start enables audio. Ctrl+C stops the server.", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()

