"""Mini-app local: foto -> vista previa -> densidad -> PDF de montaje y guia.

`stringart app` arranca un servidor en 127.0.0.1 (solo biblioteca estandar) y
abre el navegador. El flujo:

1. el diametro del aro propone clavos, grosor de hilo y densidad (editables);
2. se sube una foto (o la de ejemplo) y se ve el objetivo ya recortado;
3. se calcula la secuencia UNA vez, con margen por encima de la densidad
   recomendada: como el solver es voraz, cada prefijo de la secuencia es la
   pieza completa con ese numero de lineas;
4. el deslizador de densidad elige el prefijo y la vista previa se actualiza
   al instante (se suman o restan lineas, no se recalcula);
5. exportar escribe en output/<nombre>/ lo mismo que la CLI -- PDF con la
   plantilla 1:1, guia manos libres, secuencia -- y pasa la auditoria.
"""

from __future__ import annotations

import base64
import hashlib
import json
import math
import mimetypes
import os
import re
import subprocess
import sys
import threading
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

import cv2
import numpy as np

from . import export as ex
from . import guide as gd
from . import render as rd
from .audit import run_audit
from .audition import diagnose
from .config import Config
from .geometry import build_chord_cache, circle_mask, nail_positions, rasterize_band, thread_length_m
from .prep import load_gray, run_prep
from .solver import MAX_ALPHA, density_to_image, solve
from .suggest import (BUY_MARGIN, CHORD_TO_DIAMETER, COMMON_THREADS_MM, COVERAGE,
                      SECONDS_PER_LINE, build_config, suggest)

PAGE = Path(__file__).with_name("webapp.html")
APP_MARKER = ".stringart-app"          # solo se sobrescriben carpetas creadas por la app
PREVIEW_PX = 640
MAX_UPLOAD_BYTES = 40 * 1024 * 1024
MAX_JOBS = 3
NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,47}$")
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}


class AppError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


@dataclass
class Job:
    id: str
    cfg: Config
    image_path: Path
    image_hash: str
    recommended: int
    state: str = "running"             # running | done | error
    step: int = 0
    error: str = ""
    path: list[int] = field(default_factory=list)
    meters: list[float] = field(default_factory=list)   # hilo acumulado tras cada paso
    stop_reason: str = ""
    seconds: float = 0.0
    target: np.ndarray | None = None
    lock: threading.Lock = field(default_factory=threading.Lock)
    density: np.ndarray | None = None   # vista previa incremental
    cursor: int = 0


# ---------------------------------------------------------------------------
# Logica de la app (sin HTTP: es lo que prueban los tests)
# ---------------------------------------------------------------------------


def _float(value, name: str, lo: float, hi: float) -> float:
    try:
        v = float(value)
    except (TypeError, ValueError):
        raise AppError(400, f"{name}: se esperaba un numero") from None
    if not lo <= v <= hi:
        raise AppError(400, f"{name} debe estar entre {lo:g} y {hi:g}")
    return v


def recommended_prefix(meters: list[float], diameter_mm: float, thread_mm: float,
                       coverage: float = COVERAGE) -> int:
    """Primer prefijo cuya cobertura REAL alcanza la recomendada.

    La estimacion previa supone una longitud media de linea fija; cada foto
    hace que el solver elija lineas mas largas o mas cortas, asi que, una vez
    calculada, la densidad recomendada se mide con los metros de verdad.
    """
    disc = math.pi * diameter_mm ** 2 / 4
    target_m = coverage * disc / thread_mm / 1000.0
    last = len(meters) - 1
    hit = next((k for k, m in enumerate(meters) if m >= target_m), last)
    return last if hit >= last else max(10, int(round(hit / 10.0)) * 10)


def _png(img: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        raise AppError(500, "no se pudo codificar la imagen")
    return buf.tobytes()


class App:
    def __init__(self, out_root: Path):
        self.out = Path(out_root).resolve()
        self.uploads = self.out / "_app" / "uploads"
        self.uploads.mkdir(parents=True, exist_ok=True)
        self.images: dict[str, Path] = {}
        self.jobs: dict[str, Job] = {}
        self._solving = threading.Lock()       # un calculo a la vez: la cache pesa cientos de MB
        self._cache_key: str | None = None
        self._cache = None

    # ---- parametros --------------------------------------------------------
    def _ring(self, data: dict) -> tuple[float, int, float]:
        d = _float(data.get("diameter", 350), "el diametro", 100, 2000)
        nails = int(_float(data.get("nails") or suggest(d).nails, "los clavos", 60, 600))
        thread = _float(data.get("thread") or suggest(d).thread_mm, "el hilo", 0.05, 1.0)
        return d, nails, thread

    def _style(self, data: dict) -> tuple[str, str]:
        crop = data.get("crop", "face")
        background = data.get("background", "none")
        if crop not in ("face", "center"):
            raise AppError(400, "encuadre desconocido")
        if background not in ("none", "vignette", "oval", "grabcut"):
            raise AppError(400, "limpieza de fondo desconocida")
        return crop, background

    def _image(self, image_id: str) -> Path:
        path = self.images.get(str(image_id))
        if path is None or not path.exists():
            raise AppError(404, "no encuentro esa foto: subela de nuevo")
        return path

    def _job(self, job_id: str) -> Job:
        job = self.jobs.get(str(job_id))
        if job is None:
            raise AppError(404, "ese calculo ya no esta en memoria: vuelve a calcular")
        return job

    # ---- endpoints ---------------------------------------------------------
    def suggest(self, q: dict) -> dict:
        d = _float(q.get("d", 350), "el diametro", 100, 2000)
        nails = int(_float(q["nails"], "los clavos", 60, 600)) if q.get("nails") else None
        thread = _float(q["thread"], "el hilo", 0.05, 1.0) if q.get("thread") else None
        s = suggest(d, nails, thread)
        return {**s.as_dict(), "chord_ratio": CHORD_TO_DIAMETER, "buy_margin": BUY_MARGIN,
                "seconds_per_line": SECONDS_PER_LINE, "common_threads": list(COMMON_THREADS_MM),
                "recommended": {"nails": suggest(d).nails, "thread_mm": suggest(d).thread_mm}}

    def upload(self, body: bytes, filename: str) -> dict:
        if not body:
            raise AppError(400, "el fichero esta vacio")
        if len(body) > MAX_UPLOAD_BYTES:
            raise AppError(413, "la foto pesa mas de 40 MB")
        suffix = Path(filename or "foto.jpg").suffix.lower()
        suffix = suffix if suffix in IMAGE_SUFFIXES else ".img"
        image_id = uuid.uuid4().hex[:12]
        path = self.uploads / f"{image_id}{suffix}"
        path.write_bytes(body)
        try:
            gray, _ = load_gray(path)
        except (FileNotFoundError, ValueError) as exc:
            path.unlink(missing_ok=True)
            raise AppError(400, f"no parece una imagen: {exc}") from None
        self.images[image_id] = path
        return {"image_id": image_id, "name": Path(filename or path.name).name,
                "width": int(gray.shape[1]), "height": int(gray.shape[0])}

    def sample(self) -> dict:
        """Imagen de ejemplo: la astronauta Eileen Collins (NASA, dominio publico)."""
        from skimage import data

        rgb = data.astronaut()
        ok, buf = cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        return self.upload(buf.tobytes(), "ejemplo_astronauta.png")

    def prep(self, data: dict) -> dict:
        d, nails, thread = self._ring(data)
        crop, background = self._style(data)
        cfg = build_config(d, nails, thread, 100, crop=crop, background=background)
        image = self._image(data.get("image_id"))
        result = run_prep(image, cfg)
        small = cv2.resize(result.target, (512, 512), interpolation=cv2.INTER_AREA)
        # misma nota de aptitud que `stringart preview`: sombreado, nitidez, encuadre...
        score = diagnose(image.name, result, cfg.geometry.work_px)
        gray, _ = load_gray(image)
        warnings = list(score.notes)
        if min(gray.shape) < 1000:
            warnings.insert(0, f"foto pequena ({gray.shape[1]}x{gray.shape[0]} px): usa el original, "
                               "no una captura ni una foto reenviada por mensajeria")
        return {"target": "data:image/png;base64," + base64.b64encode(_png(small)).decode(),
                "face": result.face is not None, "notes": result.notes,
                "score": round(score.score), "warnings": warnings}

    def start_solve(self, data: dict) -> dict:
        d, nails, thread = self._ring(data)
        crop, background = self._style(data)
        image = self._image(data.get("image_id"))
        recommended = int(data.get("recommended") or suggest(d, nails, thread).lines)
        # margen por encima de la recomendada: el deslizador explora sin recalcular
        max_lines = int(min(9000, max(round(1.6 * recommended), recommended + 500)))
        cfg = build_config(d, nails, thread, max_lines, crop=crop, background=background)
        image_hash = hashlib.sha256(image.read_bytes()).hexdigest()[:16]
        if not self._solving.acquire(blocking=False):   # nada que pueda fallar despues de esto
            raise AppError(409, "ya hay un calculo en marcha: espera a que termine")
        job = Job(id=uuid.uuid4().hex[:12], cfg=cfg, image_path=image, image_hash=image_hash,
                  recommended=recommended)
        self.jobs[job.id] = job
        while len(self.jobs) > MAX_JOBS:
            self.jobs.pop(next(iter(self.jobs)))
        threading.Thread(target=self._solve, args=(job,), daemon=True).start()
        return {"job": job.id, "total": max_lines}

    def _solve(self, job: Job) -> None:
        try:
            cfg = job.cfg
            prepared = run_prep(job.image_path, cfg)
            job.target = prepared.target
            if self._cache_key != cfg.geometry_hash:
                self._cache = None                      # liberar antes de construir otra
                self._cache = build_chord_cache(cfg, None)
                self._cache_key = cfg.geometry_hash
            result = solve(cfg, prepared.target, prepared.weights, self._cache,
                           on_step=lambda n, _g, _m: setattr(job, "step", n))
            steps = ex.build_steps(cfg, result.path)
            job.path = result.path
            job.meters = [0.0] + [s.cumulative_m for s in steps]
            job.recommended = recommended_prefix(job.meters, cfg.geometry.ring_inner_mm,
                                                 cfg.thread.diameter_mm)
            job.stop_reason = result.stop_reason
            job.seconds = result.seconds
            job.state = "done"
        except Exception as exc:  # noqa: BLE001 - se muestra en la pagina
            job.state, job.error = "error", f"{type(exc).__name__}: {exc}"
        finally:
            self._solving.release()

    def status(self, job_id: str) -> dict:
        job = self._job(job_id)
        out = {"state": job.state, "step": job.step, "total": job.cfg.solver.max_lines,
               "error": job.error}
        if job.state == "done":
            out.update(n_lines=len(job.path) - 1, stop_reason=job.stop_reason,
                       seconds=round(job.seconds, 1), recommended=job.recommended,
                       meters=[round(m, 2) for m in job.meters])
        return out

    def preview(self, job_id: str, lines: int, view: str) -> bytes:
        """Simulacion del prefijo `lines`, sumando o restando lineas desde la anterior."""
        job = self._job(job_id)
        if job.state != "done":
            raise AppError(409, "el calculo aun no ha terminado")
        if view == "target":
            if job.target is None:
                raise AppError(404, "sin objetivo")
            return _png(cv2.resize(job.target, (PREVIEW_PX, PREVIEW_PX), interpolation=cv2.INTER_AREA))
        n = max(0, min(int(lines), len(job.path) - 1))
        g = job.cfg.geometry.model_copy(update={"work_px": PREVIEW_PX})
        pos = nail_positions(g)
        width = job.cfg.thread.diameter_mm / g.mm_per_px
        alpha = job.cfg.thread.opacity

        def line(k: int) -> tuple[np.ndarray, np.ndarray]:
            idx, cov = rasterize_band(pos[job.path[k]], pos[job.path[k + 1]], width,
                                      (PREVIEW_PX, PREVIEW_PX))
            return idx, -np.log1p(-np.minimum(alpha * cov, MAX_ALPHA)).astype(np.float32)

        with job.lock:
            if job.density is None:
                job.density, job.cursor = np.zeros(PREVIEW_PX * PREVIEW_PX, np.float32), 0
            while job.cursor < n:
                idx, d = line(job.cursor)
                job.density[idx] += d
                job.cursor += 1
            while job.cursor > n:
                job.cursor -= 1
                idx, d = line(job.cursor)
                job.density[idx] -= d
            np.maximum(job.density, 0.0, out=job.density)
            img = density_to_image(job.density.reshape(PREVIEW_PX, PREVIEW_PX)).astype(np.float32)
        if view in ("1", "3"):
            img = cv2.GaussianBlur(img, (0, 0), rd.acuity_sigma_px(float(view), g.mm_per_px))
        img[~circle_mask(PREVIEW_PX)] = 255
        return _png(np.clip(img + 0.5, 0, 255).astype(np.uint8))

    def export(self, data: dict) -> dict:
        job = self._job(data.get("job"))
        if job.state != "done":
            raise AppError(409, "el calculo aun no ha terminado")
        name = str(data.get("name", "")).strip()
        if not NAME_RE.match(name):
            raise AppError(400, "nombre no valido: letras, numeros, - y _ (hasta 48)")
        n = int(_float(data.get("lines"), "las lineas", 1, len(job.path) - 1))
        out = self.out / name
        if out.exists() and any(out.iterdir()) and not (out / APP_MARKER).exists():
            raise AppError(409, f"ya existe output/{name} y no la creo la app: elige otro nombre")
        out.mkdir(parents=True, exist_ok=True)
        (out / APP_MARKER).write_text(datetime.now().isoformat(timespec="seconds"), encoding="utf-8")
        for stale in out.glob("instructions_*.pdf"):    # PDFs alternativos de exportaciones viejas
            stale.unlink(missing_ok=True)

        cfg = job.cfg.override({"solver.max_lines": n})
        path = job.path[: n + 1]
        lines = list(zip(path[:-1], path[1:], strict=True))
        cfg.save(out / "config.yaml")
        if job.target is not None:
            cv2.imwrite(str(out / "target.png"), job.target)
        rendered = rd.render_all(cfg, lines)
        cv2.imwrite(str(out / f"render_{cfg.render.dpi}dpi.png"), rendered.full)
        for dist, img in rendered.views.items():
            cv2.imwrite(str(out / f"render_{dist:g}m.png"), img)
        meters = thread_length_m(cfg.geometry, path)
        (out / "solve.json").write_text(json.dumps({
            "config_hash": cfg.hash, "image_hash": job.image_hash, "path": path,
            "stop_reason": f"densidad elegida en la app: {n} de {len(job.path) - 1} lineas",
            "meters": meters, "refined": 0, "seconds": job.seconds,
        }, indent=2), encoding="utf-8")

        steps = ex.build_steps(cfg, path)
        ex.write_sequence(cfg, path, steps, out, job.image_hash)
        g = cfg.geometry
        facts = [
            ("Lineas", str(n)),
            ("Hilo necesario", f"{meters * (1 + BUY_MARGIN):.0f} m ({meters:.0f} m en la pieza)"),
            ("Clavos", f"{g.nails}, uno cada {np.pi * g.ring_inner_mm / g.nails:.1f} mm"),
            ("Diametro del circulo de clavos", f"{g.ring_inner_mm:.0f} mm"),
            ("Hilo", f"{cfg.thread.diameter_mm:.2f} mm"),
            ("Hash de configuracion", cfg.hash),
        ]
        notes: list[str] = []
        render_png = out / f"render_{min(cfg.render.view_distances_m):g}m.png"
        pdf = ex.write_pdf(cfg, name, path, steps, out, render_png, facts, on_note=notes.append)
        guide = gd.write_guide(cfg, name, path, steps, out, job.image_hash)
        audit = run_audit(out, pdf=pdf, image=job.image_path)
        return {
            "name": name, "folder": str(out), "lines": n, "meters": round(meters, 1),
            "pdf": f"/jobs/{name}/{pdf.name}", "guide": f"/jobs/{name}/{guide.name}",
            "preview": f"/jobs/{name}/render_3m.png",
            "audit_ok": bool(audit.ok), "notes": notes,      # numpy.bool_ no es JSON
            "checks": [{"name": c.name, "ok": bool(c.ok), "detail": str(c.detail)}
                       for c in audit.checks],
        }

    def open_folder(self, data: dict) -> dict:
        name = str(data.get("name", ""))
        folder = self.out / name
        if not NAME_RE.match(name) or not folder.is_dir():
            raise AppError(404, "esa carpeta no existe")
        if sys.platform.startswith("win"):
            os.startfile(folder)  # type: ignore[attr-defined]  # noqa: S606
        else:
            subprocess.Popen(["open" if sys.platform == "darwin" else "xdg-open", str(folder)])
        return {"ok": True}

    # ---- ficheros de las piezas exportadas (PDF, guia y su progreso) --------
    def job_file(self, name: str, rel: str) -> Path:
        if not NAME_RE.match(name):
            raise AppError(404, "no existe")
        root = (self.out / name).resolve()
        target = (root / rel).resolve()
        if root not in target.parents or not target.is_file():
            raise AppError(404, "no existe")
        return target

    def progress(self, name: str, body: bytes) -> None:
        if not NAME_RE.match(name) or not (self.out / name).is_dir():
            raise AppError(404, "no existe")
        try:
            data = json.loads(body or b"{}")
            gd.write_progress(self.out / name, int(data["step"]), int(data["nail"]))
        except (KeyError, TypeError, json.JSONDecodeError):
            raise AppError(400, "se esperaba {step, nail}") from None
        except ValueError as exc:
            raise AppError(409, str(exc)) from None


# ---------------------------------------------------------------------------
# HTTP
# ---------------------------------------------------------------------------


class Handler(BaseHTTPRequestHandler):
    server_version = "stringart-app"

    def log_message(self, *args) -> None:  # consola limpia
        pass

    @property
    def app(self) -> App:
        return self.server.app  # type: ignore[attr-defined]

    def _send(self, status: int, body: bytes, ctype: str, no_store: bool = True) -> None:
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        if no_store:
            self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, data: dict, status: int = 200) -> None:
        self._send(status, json.dumps(data, ensure_ascii=False).encode("utf-8"),
                   "application/json; charset=utf-8")

    def _body(self) -> bytes:
        size = int(self.headers.get("Content-Length") or 0)
        if size > MAX_UPLOAD_BYTES:
            raise AppError(413, "demasiado grande")
        return self.rfile.read(size) if size else b""

    def _route(self, method: str) -> None:
        url = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(url.query).items()}
        p = url.path
        try:
            if method == "GET":
                if p in ("/", "/index.html"):
                    return self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
                if p == "/api/suggest":
                    return self._json(self.app.suggest(q))
                if p == "/api/status":
                    return self._json(self.app.status(q.get("job", "")))
                if p == "/api/preview":
                    png = self.app.preview(q.get("job", ""), int(q.get("lines", 0)), q.get("view", "3"))
                    return self._send(200, png, "image/png")
                if p.startswith("/jobs/"):
                    _, _, name, rel = p.split("/", 3) if p.count("/") >= 3 else ("", "", "", "")
                    f = self.app.job_file(unquote(name), unquote(rel))
                    ctype = mimetypes.guess_type(f.name)[0] or "application/octet-stream"
                    return self._send(200, f.read_bytes(), ctype, no_store=f.suffix in (".json", ".html"))
            else:
                if p == "/api/upload":
                    return self._json(self.app.upload(self._body(), unquote(self.headers.get("X-Filename", ""))))
                if p == "/api/sample":
                    return self._json(self.app.sample())
                if p.startswith("/jobs/") and p.endswith("/progress"):
                    self.app.progress(unquote(p.split("/")[2]), self._body())
                    self.send_response(204)
                    self.end_headers()
                    return None
                data = json.loads(self._body() or b"{}")
                handlers = {"/api/prep": self.app.prep, "/api/solve": self.app.start_solve,
                            "/api/export": self.app.export, "/api/open": self.app.open_folder}
                if p in handlers:
                    return self._json(handlers[p](data))
            self._json({"error": "no existe"}, 404)
        except AppError as exc:
            self._json({"error": str(exc)}, exc.status)
        except json.JSONDecodeError:
            self._json({"error": "peticion mal formada"}, 400)
        except Exception as exc:  # noqa: BLE001 - mejor un mensaje que una conexion cortada
            self._json({"error": f"{type(exc).__name__}: {exc}"}, 500)

    def do_GET(self) -> None:  # noqa: N802
        self._route("GET")

    def do_POST(self) -> None:  # noqa: N802
        self._route("POST")


def make_server(out_root: Path = Path("output"), port: int = 8770,
                host: str = "127.0.0.1") -> tuple[ThreadingHTTPServer, str]:
    server = ThreadingHTTPServer((host, port), Handler)
    server.app = App(out_root)  # type: ignore[attr-defined]
    server.daemon_threads = True
    return server, f"http://{host}:{server.server_address[1]}/"
