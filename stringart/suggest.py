"""Valores de partida a partir del diametro del aro: clavos, hilo y densidad.

Todas las reglas estan calibradas con una pieza real bordada a mano: 221 clavos
sobre 350 mm, hilo de 0,15 mm, y la densidad que se eligio mirando la pieza
(entre 1700 y 1800 lineas). Son puntos de partida razonables, no verdades: la
mini-app y la CLI los dejan editar todos.

La densidad se expresa como *cobertura*: cuantas capas de hilo hay de media
sobre el disco (area de hilo / area del disco). Es la magnitud que decide si la
pieza sale ligera o empastada, y no depende del tamano: un aro el doble de
grande necesita el doble de lineas para la misma cobertura con el mismo hilo.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

from .config import Config

NAIL_SPACING_MM = 5.0      # 221 clavos en 350 mm -> 4,98 mm entre clavos
MIN_NAILS, MAX_NAILS = 100, 400
THREAD_PER_DIAMETER = 1 / 2300   # 350 mm -> 0,15 mm
COMMON_THREADS_MM = (0.10, 0.12, 0.15, 0.18, 0.20, 0.25, 0.30, 0.35, 0.40)
COVERAGE = 0.85            # capas medias de hilo: 0,82 se vio ligera, 0,96 ya cargada
COVERAGE_RANGE = (0.4, 1.4)
CHORD_TO_DIAMETER = 0.88   # linea media / diametro, medido (incluye la vuelta al clavo)
SECONDS_PER_LINE = 6.0     # ritmo comodo bordando con la guia en modo automatico
BUY_MARGIN = 0.10

# Ajustes del preprocesado y del solver que dieron mejor resultado con fotos de
# movil normales (ver README, "Lo que aprendimos midiendo").
TUNED: dict[str, object] = {
    "prep.crop": "face",
    "prep.clahe_clip": 0.0,
    "prep.auto_levels": True,
    "prep.sigmoid_k": 5.0,
    "prep.sigmoid_center": 0.45,
    "prep.background_weight": 0.6,
    "prep.auto_face_weights": True,
    "prep.face_weight": 2.0,
    "prep.eye_weight": 3.0,
    "prep.mouth_weight": 2.6,
    "solver.model": "optical",
    "solver.len_pow": 1.0,
    "solver.min_gain": 0.0,
    "solver.max_reuse": 2,
    "solver.checkpoint_every": 0,
}


@dataclass(slots=True)
class Suggestion:
    diameter_mm: float
    nails: int
    spacing_mm: float
    thread_mm: float
    min_gap: int
    coverage: float
    lines: int
    meters: float
    meters_to_buy: float
    hours: float
    work_px: int
    render_dpi: int

    def as_dict(self) -> dict:
        return asdict(self)


def suggest_nails(diameter_mm: float) -> int:
    return int(min(MAX_NAILS, max(MIN_NAILS, round(math.pi * diameter_mm / NAIL_SPACING_MM))))


def suggest_thread(diameter_mm: float) -> float:
    """El grosor comercial mas cercano a la regla: hilo mas grueso en aros mas grandes."""
    ideal = diameter_mm * THREAD_PER_DIAMETER
    return min(COMMON_THREADS_MM, key=lambda t: abs(t - ideal))


def min_gap_for(nails: int) -> int:
    """Separacion minima entre clavos de una cuerda: 15 con 221 clavos, proporcional."""
    return max(4, round(nails * 15 / 221))


def lines_for_coverage(diameter_mm: float, thread_mm: float, coverage: float) -> int:
    disc = math.pi * diameter_mm ** 2 / 4
    return max(1, round(coverage * disc / (thread_mm * CHORD_TO_DIAMETER * diameter_mm)))


def coverage_for_lines(diameter_mm: float, thread_mm: float, lines: int) -> float:
    disc = math.pi * diameter_mm ** 2 / 4
    return lines * thread_mm * CHORD_TO_DIAMETER * diameter_mm / disc


def meters_for_lines(diameter_mm: float, lines: int) -> float:
    return lines * CHORD_TO_DIAMETER * diameter_mm / 1000.0


def work_px_for(nails: int, min_gap: int) -> int:
    """Resolucion de trabajo que mantiene la cache de cuerdas por debajo de ~350 MB."""
    chords = nails * (nails - 1) / 2 - nails * (min_gap - 1)
    budget = 350e6 / (15.3 * max(chords, 1.0))     # bytes por cuerda y pixel, medido
    return int(min(1000, max(600, budget)))


def render_dpi_for(diameter_mm: float, max_px: int = 6000) -> int:
    """300 dpi salvo en aros grandes, donde se limita para no pasar de max_px de lado."""
    return int(min(300, max(72, math.floor(max_px * 25.4 / diameter_mm))))


def suggest(diameter_mm: float, nails: int | None = None, thread_mm: float | None = None,
            coverage: float = COVERAGE) -> Suggestion:
    if not 50 <= diameter_mm <= 2000:
        raise ValueError("el diametro debe estar entre 50 y 2000 mm")
    nails = int(nails) if nails else suggest_nails(diameter_mm)
    thread_mm = float(thread_mm) if thread_mm else suggest_thread(diameter_mm)
    gap = min_gap_for(nails)
    lines = lines_for_coverage(diameter_mm, thread_mm, coverage)
    lines = max(50, int(round(lines / 50.0)) * 50)            # numeros redondos
    meters = meters_for_lines(diameter_mm, lines)
    return Suggestion(
        diameter_mm=float(diameter_mm),
        nails=nails,
        spacing_mm=round(math.pi * diameter_mm / nails, 2),
        thread_mm=thread_mm,
        min_gap=gap,
        coverage=round(coverage_for_lines(diameter_mm, thread_mm, lines), 3),
        lines=lines,
        meters=round(meters, 1),
        meters_to_buy=round(meters * (1 + BUY_MARGIN)),
        hours=round(lines * SECONDS_PER_LINE / 3600, 1),
        work_px=work_px_for(nails, gap),
        render_dpi=render_dpi_for(diameter_mm),
    )


def build_config(diameter_mm: float, nails: int, thread_mm: float, max_lines: int, *,
                 crop: str = "face", background: str = "none",
                 base: Config | None = None) -> Config:
    """Configuracion completa para un aro dado, con los ajustes afinados de serie."""
    gap = min_gap_for(nails)
    overrides = {
        **TUNED,
        "geometry.ring_inner_mm": float(diameter_mm),
        "geometry.ring_outer_mm": float(diameter_mm) + 50.0,
        "geometry.nails": int(nails),
        "geometry.min_gap": gap,
        "geometry.work_px": work_px_for(nails, gap),
        "thread.diameter_mm": float(thread_mm),
        "solver.max_lines": int(max_lines),
        "render.dpi": render_dpi_for(diameter_mm),
        "prep.crop": crop,
        "prep.background_mode": background,
    }
    return (base or Config()).override(overrides)
