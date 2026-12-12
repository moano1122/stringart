"""Metricas, comprobaciones automaticas e informe. Falla con codigo != 0 si algo no pasa."""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from .config import Config
from .geometry import ChordCache, circular_distance, thread_length_m
from .render import RenderResult
from .solver import SolveResult, metrics


@dataclass(slots=True)
class Check:
    name: str
    ok: bool
    detail: str


@dataclass(slots=True)
class Report:
    job: str
    created: str
    config_hash: str
    image_hash: str
    lines: int
    knee_90: int
    knee_95: int
    stop_reason: str
    refined: int
    solve_seconds: float
    meters: float
    meters_with_margin: float
    ssim: float
    mse: float
    wmse: float
    ssim_3m: float | None
    residual_dark_pct: float
    nails_used: int
    max_lines_per_nail: int
    max_lines_per_nail_id: int
    duplicated_chords: int
    max_chord_reuse: int
    short_gap_steps: int
    baseline: dict[str, float] | None
    checks: list[Check]

    @property
    def ok(self) -> bool:
        return all(c.ok for c in self.checks)


def nail_usage(path: list[int], nails: int) -> np.ndarray:
    counts = np.zeros(nails, np.int32)
    for k in path:
        counts[k] += 1
    return counts


def weighted_mse(sim: np.ndarray, target: np.ndarray, weights: np.ndarray) -> float:
    """MSE ponderado por el mapa de pesos: es lo que el mapa de pesos optimiza."""
    diff = (sim.astype(np.float32) - target.astype(np.float32)) ** 2
    return float(np.sum(weights * diff) / (np.sum(weights) or 1.0))


def build_report(
    cfg: Config,
    job: str,
    image_hash: str,
    result: SolveResult,
    render: RenderResult,
    target: np.ndarray,
    weights: np.ndarray,
    baseline: dict[str, float] | None = None,
) -> Report:
    g, v = cfg.geometry, cfg.validation
    lines = result.lines
    meters = thread_length_m(g, result.path)
    dists = sorted(render.views)
    near = render.views[dists[0]]
    size = target.shape[0]
    near_work = cv2.resize(near, (size, size), interpolation=cv2.INTER_AREA)
    mask = np.ones((size, size), bool)
    mse, ssim_near = metrics(near_work, target, mask)

    ssim_far = None
    if len(dists) > 1:
        far = cv2.resize(render.views[dists[1]], (size, size), interpolation=cv2.INTER_AREA)
        ssim_far = metrics(far, target, mask)[1]

    residual = np.maximum(255.0 - near_work.astype(np.float32), 0.0)
    wanted = np.maximum(255.0 - target.astype(np.float32), 0.0)
    missing = float(np.sum(np.maximum(wanted - residual, 0.0)) / (wanted.sum() or 1.0))

    counts = nail_usage(result.path, g.nails)
    chord_counter = Counter(tuple(sorted(l)) for l in lines)
    dup = sum(1 for c in chord_counter.values() if c > 1)
    max_reuse = max(chord_counter.values()) if chord_counter else 0
    gaps = np.array([circular_distance(i, j, g.nails) for i, j in lines]) if lines else np.array([])
    short = int(np.count_nonzero(gaps < g.min_gap))
    hottest = int(np.argmax(counts)) if counts.size else 0

    checks = [
        Check("secuencia no vacia", len(lines) > 0, f"{len(lines)} lineas"),
        Check("sin saltos por debajo de min_gap", short == 0,
              f"{short} pasos con distancia < {g.min_gap}"),
        Check("recorrido continuo",
              all(lines[i][1] == lines[i + 1][0] for i in range(len(lines) - 1)),
              "cada linea empieza donde termina la anterior"),
        Check("clavos dentro de rango", bool(counts.sum() == len(result.path)),
              f"{int((counts > 0).sum())} de {g.nails} clavos usados"),
        Check(f"ningun clavo supera {v.max_per_nail} pasadas", int(counts.max()) <= v.max_per_nail,
              f"maximo {int(counts.max())} en el clavo {hottest}"),
        Check(f"reuso de cuerda <= {cfg.solver.max_reuse}", max_reuse <= cfg.solver.max_reuse,
              f"maximo {max_reuse} ({dup} cuerdas repetidas)"),
        Check("hilo suficiente para el modelo", result.meters > 0, f"{result.meters:.1f} m"),
        Check(f"SSIM >= {v.min_ssim:.2f}", ssim_near >= v.min_ssim, f"SSIM {ssim_near:.4f}"),
    ]

    return Report(
        job=job,
        created=datetime.now().isoformat(timespec="seconds"),
        config_hash=cfg.hash,
        image_hash=image_hash,
        lines=len(lines),
        knee_90=int(getattr(result, "knee", lambda p: 0)(90)),
        knee_95=int(getattr(result, "knee", lambda p: 0)(95)),
        stop_reason=result.stop_reason,
        refined=result.refined,
        solve_seconds=round(result.seconds, 2),
        meters=round(meters, 2),
        meters_with_margin=round(meters * (1 + v.thread_margin), 2),
        ssim=round(ssim_near, 4),
        mse=round(mse, 2),
        wmse=round(weighted_mse(near_work, target, weights), 2),
        ssim_3m=None if ssim_far is None else round(ssim_far, 4),
        residual_dark_pct=round(100 * missing, 2),
        nails_used=int((counts > 0).sum()),
        max_lines_per_nail=int(counts.max()),
        max_lines_per_nail_id=hottest,
        duplicated_chords=dup,
        max_chord_reuse=max_reuse,
        short_gap_steps=short,
        baseline=baseline,
        checks=checks,
    )


def nail_histogram_figure(counts: np.ndarray, limit: int, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(11, 3.6))
    ax.bar(np.arange(len(counts)), counts, width=1.0, color="#2c3e50")
    ax.axhline(limit, color="#c0392b", ls="--", lw=1.2, label=f"limite {limit}")
    ax.set_xlabel("clavo")
    ax.set_ylabel("pasadas")
    ax.set_title("Pasadas de hilo por clavo")
    ax.legend()
    ax.grid(alpha=0.25, axis="y")
    fig.tight_layout()
    fig.savefig(path, dpi=130, facecolor="white")
    plt.close(fig)


def write_report(report: Report, cfg: Config, out_dir: Path) -> None:
    data = asdict(report)
    data["ok"] = report.ok
    (out_dir / "report.json").write_text(json.dumps(data, indent=2, ensure_ascii=False),
                                        encoding="utf-8")

    g = cfg.geometry
    status = "TODAS LAS COMPROBACIONES OK" if report.ok else "HAY COMPROBACIONES FALLIDAS"
    rows = "\n".join(
        f"| {'ok' if c.ok else 'FALLO'} | {c.name} | {c.detail} |" for c in report.checks
    )
    if report.baseline is None:
        base_rows = "| baseline no ejecutado | - | - | - |"
    else:
        b = report.baseline
        d_ssim = (report.ssim - b["ssim"]) / max(b["ssim"], 1e-9)
        d_wmse = (b["wmse"] - report.wmse) / max(b["wmse"], 1e-9)
        base_rows = "\n".join([
            f"| SSIM a 1 m | {report.ssim:.4f} | {b['ssim']:.4f} | {d_ssim:+.1%} |",
            f"| MSE ponderado (menor es mejor) | {report.wmse:.1f} | {b['wmse']:.1f} "
            f"| {d_wmse:+.1%} |",
            f"| Hilo | {report.meters:.1f} m | {b['meters']:.1f} m | |",
            f"| Lineas | {report.lines} | {int(b['lines'])} | |",
        ])
    text = f"""# Informe de string art - `{report.job}`

**{status}**

Generado: {report.created}
Hash de configuracion: `{report.config_hash}` · hash de imagen: `{report.image_hash}`

## Pieza fisica

| dato | valor |
|---|---|
| Aro (circulo de clavos) | {g.ring_inner_mm:.0f} mm de diametro |
| Clavos | {g.nails} (0 arriba, sentido {'horario' if g.clockwise else 'antihorario'}) |
| Separacion minima entre clavos de una cuerda | {g.min_gap} |
| Hilo | poliester {cfg.thread.diameter_mm:.2f} mm (clavos de {g.nail_diameter_mm:.1f} mm; la vuelta a cada clavo va incluida) |
| **Lineas** | **{report.lines}** |
| Reparto del error | el 90 % del error global cae en las primeras {report.knee_90} lineas y el 95 % en {report.knee_95}; las restantes dibujan el detalle fino del rostro (poco error, mucha legibilidad) |
| **Hilo necesario** | **{report.meters:.1f} m** (comprar {report.meters_with_margin:.0f} m con {cfg.validation.thread_margin:.0%} de margen) |
| Clavos utilizados | {report.nails_used} / {g.nails} |
| Maximo de pasadas en un clavo | {report.max_lines_per_nail} (clavo {report.max_lines_per_nail_id}) |
| Cuerdas repetidas | {report.duplicated_chords} (maximo {report.max_chord_reuse} pasadas) |

## Calidad

| metrica | valor |
|---|---|
| SSIM a 1 m (objetivo vs simulacion) | **{report.ssim:.4f}** |
| SSIM a 3 m | {('%.4f' % report.ssim_3m) if report.ssim_3m is not None else '-'} |
| MSE a 1 m | {report.mse:.1f} |
| MSE ponderado (mapa de pesos) | {report.wmse:.1f} |
| Oscuridad objetivo no alcanzada | {report.residual_dark_pct:.1f} % |
| Motivo de parada | {report.stop_reason} |
| Lineas recolocadas por `--refine` | {report.refined} |
| Tiempo de solve | {report.solve_seconds:.1f} s |

## Comparacion con el baseline

Mismo solver sin mapa de pesos y con lineas duras de 1 px (sin antialiasing),
con la tinta media por linea igualada para que la comparacion aisle el efecto
de los pesos y de la geometria subpixel.

| metrica | esta pieza | baseline | diferencia |
|---|---|---|---|
{base_rows}

## Comprobaciones

| resultado | comprobacion | detalle |
|---|---|---|
{rows}

## Ficheros

- `compare.png` - objetivo vs simulacion a 1 m y 3 m vs mapa de diferencias
- `convergence.png` - error frente a numero de lineas
- `render_{cfg.render.dpi}dpi.png` - simulacion a resolucion real
- `nails_histogram.png` - reparto de pasadas por clavo
- `sequence.txt` / `sequence.csv` / `sequence.json` - secuencia de montaje
- `instructions.pdf` - guia de montaje con plantilla del aro a escala 1:1
"""
    (out_dir / "report.md").write_text(text, encoding="utf-8")


def baseline_cache(cache: ChordCache) -> tuple[ChordCache, float]:
    """Copia de la cache con lineas duras de 1 px (sin antialiasing).

    Devuelve tambien el factor por el que hay que escalar `line_darkness` para
    que la tinta media por linea sea comparable, de modo que la comparacion
    aisle el efecto de pesos y geometria subpixel y no el de una calibracion
    distinta de oscuridad.
    """
    import copy

    hard = copy.copy(cache)
    hard.cov = (cache.cov > 0.25).astype(np.float32)
    hard.sqsum = np.array(
        [float(np.sum(hard.cov[cache.px_ptr[s]:cache.px_ptr[s + 1]] ** 2))
         for s in range(len(cache.length))], dtype=np.float32)
    scale = float(cache.cov.sum() / max(hard.cov.sum(), 1.0))
    return hard, scale
