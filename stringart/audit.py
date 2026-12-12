"""Auditoria previa al bordado: los ficheros de mesa son exactamente lo simulado.

Se ejecuta sobre la carpeta de un trabajo y no se fia de nada en memoria: lee
`sequence.txt` (lo que se va a bordar), lo cruza con `solve.json`,
`sequence.json`, `sequence.csv` y el PDF, y vuelve a renderizar la pieza desde
esa secuencia para compararla pixel a pixel con `render_<dpi>dpi.png`.
Bordar 2500 lineas lleva horas; esto tarda diez segundos.
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .config import Config
from .geometry import circular_distance, thread_length_m
from .render import finish, render_lines
from .validate import Check

SEQUENCE_HEADER = "Secuencia - pasos"   # cabecera de cada pagina de secuencia del PDF


@dataclass(slots=True)
class Audit:
    checks: list[Check]
    lines: int
    meters: float

    @property
    def ok(self) -> bool:
        return all(c.ok for c in self.checks)


def _pdf_numbers(pdf: Path) -> list[int] | None:
    try:
        import pypdfium2 as pdfium
    except ImportError:
        return None
    doc = pdfium.PdfDocument(str(pdf))
    out: list[int] = []
    # la plantilla ocupa mas o menos hojas segun el diametro: se buscan las paginas
    # de secuencia por su cabecera, no por posicion
    for p in range(len(doc)):
        text = doc[p].get_textpage().get_text_range()
        if SEQUENCE_HEADER in text:
            out += [int(t) for t in re.findall(r"\d+", text)]
    return out


def steps_in_pdf(pdf: Path, path: list[int]) -> int | None:
    """Cuantos pares (paso, clavo) aparecen en el PDF, en orden. None si no hay lector."""
    numbers = _pdf_numbers(pdf)
    if numbers is None:
        return None
    expected: list[int] = []
    for k in range(len(path) - 1):
        expected += [k + 1, path[k + 1]]
    i = 0
    for n in numbers:
        if i < len(expected) and n == expected[i]:
            i += 1
    return i // 2


def run_audit(job_dir: Path, pdf: Path | None = None, image: Path | None = None) -> Audit:
    cfg = Config.load(job_dir / "config.yaml")
    g = cfg.geometry
    checks: list[Check] = []

    path = [int(t) for t in (job_dir / "sequence.txt").read_text(encoding="utf-8").split()]
    solved = json.loads((job_dir / "solve.json").read_text(encoding="utf-8"))["path"]
    seq = json.loads((job_dir / "sequence.json").read_text(encoding="utf-8"))
    with (job_dir / "sequence.csv").open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    n = len(path) - 1

    checks.append(Check("sequence.txt es la secuencia resuelta (solve.json)", path == solved,
                        f"{n} pasos"))
    checks.append(Check("sequence.json coincide", path == seq.get("path"), ""))
    checks.append(Check("sequence.csv coincide paso a paso", len(rows) == n and all(
        int(r["paso"]) == k + 1 and int(r["desde"]) == path[k] and int(r["hasta"]) == path[k + 1]
        for k, r in enumerate(rows)), f"{len(rows)} filas"))
    checks.append(Check("empieza en el clavo configurado", path[0] == cfg.solver.start_nail,
                        f"clavo {path[0]}"))
    checks.append(Check("clavos dentro de rango", all(0 <= v < g.nails for v in path),
                        f"0..{g.nails - 1}"))
    gaps = [circular_distance(a, b, g.nails) for a, b in zip(path, path[1:])]
    checks.append(Check(f"ningun salto por debajo de min_gap ({g.min_gap})",
                        bool(gaps) and min(gaps) >= g.min_gap, f"minimo {min(gaps) if gaps else '-'}"))
    checks.append(Check("hash de configuracion", seq.get("config_hash") == cfg.hash, cfg.hash))
    if image is not None:
        digest = hashlib.sha256(Path(image).read_bytes()).hexdigest()[:16]
        checks.append(Check("hash de la foto original", seq.get("image_hash") == digest, digest))
    meters = thread_length_m(g, path)
    checks.append(Check("metros de hilo del informe", abs(seq.get("total_m", -1) - meters) < 0.01,
                        f"{meters:.2f} m"))

    render_png = job_dir / f"render_{cfg.render.dpi}dpi.png"
    saved = cv2.imread(str(render_png), cv2.IMREAD_GRAYSCALE)
    full = finish(cfg, render_lines(cfg, list(zip(path, path[1:]))))
    same = saved is not None and saved.shape == full.shape and np.array_equal(saved, full)
    differing = int(np.count_nonzero(saved != full)) if saved is not None and saved.shape == full.shape else -1
    checks.append(Check("re-render desde sequence.txt == render guardado, pixel a pixel", same,
                        f"{full.shape[0]} px, pixeles distintos: {differing}"))

    pdf = pdf or (job_dir / "instructions.pdf")
    if pdf.exists():
        found = steps_in_pdf(pdf, path)
        if found is None:
            checks.append(Check("PDF: pasos en orden", True,
                                "no comprobado: instala pypdfium2 (pip install -e .[dev])"))
        else:
            checks.append(Check("PDF: todos los pasos (paso, clavo) en orden", found == n,
                                f"{found} de {n} en {pdf.name}"))
    else:
        checks.append(Check("PDF de instrucciones presente", False, f"no existe {pdf.name}"))

    guide = job_dir / "guia.html"
    if guide.exists():
        from .guide import read_guide_payload

        try:
            payload = read_guide_payload(guide)
            same = payload.get("path") == path and payload.get("config_hash") == cfg.hash
            detail = f"{len(payload.get('path', [])) - 1} pasos embebidos"
        except (ValueError, json.JSONDecodeError) as exc:
            same, detail = False, f"no se pudo leer: {exc}"
        checks.append(Check("guia.html lleva la misma secuencia y configuracion", same, detail))
        if same and pdf.exists():
            # comparacion directa guia -> PDF, sin pasar por sequence.txt: los pares
            # (paso, clavo) del PDF son exactamente los de la secuencia embebida
            found = steps_in_pdf(pdf, payload["path"])
            if found is not None:
                checks.append(Check("PDF y guia.html coinciden paso a paso", found == n,
                                    f"{found} de {n} pares (paso, clavo) iguales y en orden"))

    return Audit(checks=checks, lines=n, meters=meters)
