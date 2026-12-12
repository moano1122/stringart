"""Interfaz de linea de comandos: app | suggest | prep | solve | render | export | validate | all | audit | guide | preview | sweep."""

from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import typer
from rich.console import Console
from rich.progress import (BarColumn, MofNCompleteColumn, Progress, SpinnerColumn,
                           TextColumn, TimeElapsedColumn, TimeRemainingColumn)
from rich.table import Table

from . import audit as ad
from . import audition as au
from . import export as ex
from . import guide as gd
from . import prep as pp
from . import render as rd
from . import validate as va
from .config import Config, parse_overrides
from .geometry import build_chord_cache, circle_mask
from .solver import metrics, solve

# las consolas de Windows suelen venir en cp1252 y rich escribe caracteres
# unicode (spinner, barras, separadores): sin esto el pipeline muere al imprimir
for _stream in (sys.stdout, sys.stderr):
    if getattr(_stream, "encoding", "") and _stream.encoding.lower().replace("-", "") != "utf8":
        try:
            _stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]
        except (AttributeError, OSError):  # pragma: no cover
            pass

app = typer.Typer(add_completion=False, no_args_is_help=True,
                  help="Generador profesional de string art (foto -> secuencia de hilo).")
console = Console()

CONFIG_OPT = typer.Option(None, "--config", "-c", help="YAML de configuracion.")
IMAGE_OPT = typer.Option(None, "--image", "-i", help="Imagen de entrada.")
JOB_OPT = typer.Option("job", "--job", "-j", help="Nombre del trabajo (carpeta en output/).")
OUT_OPT = typer.Option(Path("output"), "--out", "-o", help="Directorio raiz de salida.")
SET_OPT = typer.Option(None, "--set", "-s", help="Override tipo solver.max_lines=3000.")
CACHE_OPT = typer.Option(False, "--cache/--no-cache",
                         help="Guardar la cache de cuerdas en disco (util con work_px alto).")


# ---------------------------------------------------------------------------
# Utilidades de trabajo
# ---------------------------------------------------------------------------


def _load_config(config: Optional[Path], overrides: Optional[list[str]]) -> Config:
    cfg = Config.load(config)
    extra = parse_overrides(overrides)
    return cfg.override(extra) if extra else cfg


def _job_dir(out: Path, job: str) -> Path:
    d = out / job
    d.mkdir(parents=True, exist_ok=True)
    return d


def _file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def _progress() -> Progress:
    return Progress(
        SpinnerColumn(),
        TextColumn("[bold blue]{task.description}"),
        BarColumn(bar_width=32),
        MofNCompleteColumn(),
        TextColumn("{task.fields[info]}"),
        TimeElapsedColumn(),
        TimeRemainingColumn(),
        console=console,
        transient=False,
    )


def _cache(cfg: Config, use_disk: bool):
    with console.status("[cyan]preparando cuerdas..."):
        cache = build_chord_cache(cfg, Path(".cache") if use_disk else None)
    console.print(f"  cuerdas: [bold]{cache.n_chords}[/] · "
                  f"candidatas por clavo: {cache.nail_ptr[1] - cache.nail_ptr[0]} · "
                  f"pixeles cacheados: {len(cache.idx) / 1e6:.1f} M")
    return cache


def _save_solution(job_dir: Path, cfg: Config, result, image_hash: str) -> None:
    (job_dir / "solve.json").write_text(json.dumps({
        "config_hash": cfg.hash,
        "image_hash": image_hash,
        "path": result.path,
        "stop_reason": result.stop_reason,
        "meters": result.meters,
        "refined": result.refined,
        "seconds": result.seconds,
        "knee": {str(k): result.knee(k) for k in (90, 95, 98)},
        "history": [{"lines": h.lines, "mse": h.mse, "ssim": h.ssim,
                     "residual_frac": h.residual_frac, "meters": h.meters}
                    for h in result.history],
    }, indent=2), encoding="utf-8")


def _load_solution(job_dir: Path) -> dict:
    f = job_dir / "solve.json"
    if not f.exists():
        raise typer.BadParameter(f"no existe {f}; ejecuta primero `stringart solve`")
    return json.loads(f.read_text(encoding="utf-8"))


def _load_target(job_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    target = cv2.imread(str(job_dir / "target.png"), cv2.IMREAD_GRAYSCALE)
    if target is None:
        raise typer.BadParameter(f"no existe {job_dir / 'target.png'}; ejecuta `stringart prep`")
    weights = np.load(job_dir / "weights.npy")
    return target, weights


# ---------------------------------------------------------------------------
# prep
# ---------------------------------------------------------------------------


def _do_prep(cfg: Config, image: Path, job_dir: Path, skip: bool) -> pp.PrepResult:
    result = pp.run_prep(image, cfg, skip=skip)
    cv2.imwrite(str(job_dir / "target.png"), result.target)
    np.save(job_dir / "weights.npy", result.weights)
    wmax = float(result.weights.max()) or 1.0
    cv2.imwrite(str(job_dir / "weights.png"),
                np.clip(result.weights / wmax * 255, 0, 255).astype(np.uint8))
    rd.prep_report_figure(result.original, result.target, result.weights,
                          job_dir / "prep_report.png", result.notes)
    for note in result.notes:
        console.print(f"  [dim]{note}[/]")
    console.print(f"  pesos: min {result.weights[circle_mask(cfg.geometry.work_px)].min():.2f} · "
                  f"max {wmax:.2f} · elipses: {len(result.ellipses)}")
    return result


@app.command()
def prep(config: Optional[Path] = CONFIG_OPT, image: Path = IMAGE_OPT, job: str = JOB_OPT,
         out: Path = OUT_OPT, set_: Optional[list[str]] = SET_OPT,
         skip_prep: bool = typer.Option(False, "--skip-prep",
                                        help="Usar la imagen tal cual (solo validarla).")):
    """Recorta, ajusta curvas y genera el objetivo y el mapa de pesos."""
    cfg = _load_config(config, set_)
    job_dir = _job_dir(out, job)
    cfg.save(job_dir / "config.yaml")
    console.rule(f"[bold]prep · {job}")
    _do_prep(cfg, image, job_dir, skip_prep)
    console.print(f"[green]listo[/] -> {job_dir}")


# ---------------------------------------------------------------------------
# solve
# ---------------------------------------------------------------------------


def _do_solve(cfg: Config, target, weights, cache, job_dir: Path):
    progress_dir = job_dir / "progress"
    progress_dir.mkdir(exist_ok=True)
    with _progress() as bar:
        task = bar.add_task("bordando", total=cfg.solver.max_lines, info="")

        def on_step(n: int, gain: float, meters: float) -> None:
            bar.update(task, completed=n, info=f"{meters:6.1f} m")

        def on_checkpoint(cp, sim) -> None:
            cv2.imwrite(str(progress_dir / f"{cp.lines:05d}.png"), sim)
            bar.console.print(f"  [dim]{cp.lines:5d} lineas · MSE {cp.mse:7.1f} · "
                              f"SSIM {cp.ssim:.4f} · residual {cp.residual_frac:5.1%} · "
                              f"{cp.meters:6.1f} m[/]")

        result = solve(cfg, target, weights, cache, on_step=on_step, checkpoint=on_checkpoint)
        bar.update(task, completed=result.n_lines, total=result.n_lines)
    knees = {k: result.knee(k) for k in (90, 95, 98)}
    rd.convergence_figure(result.history, job_dir / "convergence.png", result.n_lines, knees)
    console.print(f"  {result.n_lines} lineas · {result.meters:.1f} m · "
                  f"{result.seconds:.1f} s · parada: [italic]{result.stop_reason}[/]")
    console.print(f"  reparto del error: el 90 % del error global cae en las primeras "
                  f"{knees[90]} lineas, el 95 % en {knees[95]}, el 98 % en {knees[98]}; "
                  f"[dim]el resto son el detalle fino del rostro, no sobran[/]")
    if cfg.solver.refine:
        console.print(f"  refine: {result.refined} nodos recolocados")
    return result


@app.command(name="solve")
def solve_cmd(config: Optional[Path] = CONFIG_OPT, job: str = JOB_OPT, out: Path = OUT_OPT,
              image: Optional[Path] = IMAGE_OPT, set_: Optional[list[str]] = SET_OPT,
              cache_disk: bool = CACHE_OPT,
              refine: bool = typer.Option(False, "--refine",
                                          help="Pasada de quitar-y-recolocar.")):
    """Calcula la secuencia de hilo a partir del objetivo ya preparado."""
    cfg = _load_config(config, set_)
    if refine:
        cfg = cfg.override({"solver.refine": True})
    job_dir = _job_dir(out, job)
    console.rule(f"[bold]solve · {job}")
    target, weights = _load_target(job_dir)
    cache = _cache(cfg, cache_disk)
    result = _do_solve(cfg, target, weights, cache, job_dir)
    image_hash = _file_hash(image) if image else "-"
    _save_solution(job_dir, cfg, result, image_hash)
    console.print(f"[green]listo[/] -> {job_dir / 'solve.json'}")


# ---------------------------------------------------------------------------
# render
# ---------------------------------------------------------------------------


def _do_render(cfg: Config, lines, job_dir: Path, target) -> rd.RenderResult:
    with _progress() as bar:
        task = bar.add_task("render fisico", total=len(lines), info=f"{rd.render_size(cfg)} px")
        result = rd.render_all(cfg, lines, progress=lambda n: bar.update(task, completed=n))
    cv2.imwrite(str(job_dir / f"render_{cfg.render.dpi}dpi.png"), result.full)
    for dist, img in result.views.items():
        cv2.imwrite(str(job_dir / f"render_{dist:g}m.png"), img)
    size = target.shape[0]
    near = cv2.resize(result.views[min(result.views)], (size, size), interpolation=cv2.INTER_AREA)
    value = metrics(near, target, np.ones_like(target, bool))[1]
    rd.compare_figure(target, result, job_dir / "compare.png", value)
    console.print(f"  {result.size_px} px ({cfg.render.dpi} dpi, "
                  f"{result.mm_per_px * 1000:.0f} um/px) · SSIM a "
                  f"{min(result.views):g} m: [bold]{value:.4f}[/]")
    return result


@app.command()
def render(config: Optional[Path] = CONFIG_OPT, job: str = JOB_OPT, out: Path = OUT_OPT,
           set_: Optional[list[str]] = SET_OPT, cache_disk: bool = CACHE_OPT,
           animate: bool = typer.Option(False, "--animate", help="Genera animation.mp4.")):
    """Simula la pieza a resolucion real y genera las vistas a distancia."""
    cfg = _load_config(config, set_)
    job_dir = _job_dir(out, job)
    console.rule(f"[bold]render · {job}")
    target, _ = _load_target(job_dir)
    data = _load_solution(job_dir)
    path = data["path"]
    lines = [(path[i], path[i + 1]) for i in range(len(path) - 1)]
    _do_render(cfg, lines, job_dir, target)
    if animate or cfg.render.animate:
        cache = _cache(cfg, cache_disk)
        with console.status("[cyan]generando animacion..."):
            ok = rd.animation(cfg, cache, lines, job_dir / "animation.mp4")
        console.print("  animacion lista" if ok else "  [yellow]sin codec mp4 disponible[/]")
    console.print(f"[green]listo[/] -> {job_dir}")


# ---------------------------------------------------------------------------
# validate
# ---------------------------------------------------------------------------


def _baseline_metrics(cfg: Config, target, weights, cache, job_dir: Path) -> dict[str, float]:
    """Mismo solver sin mapa de pesos y sin antialiasing, renderizado igual."""
    hard, scale = va.baseline_cache(cache)
    # se iguala la tinta media por linea para que la comparacion aisle el efecto
    # de los pesos y de la geometria subpixel, no el de otra calibracion
    tuned = ({"thread.opacity": min(1.0, cfg.thread.opacity * scale)}
             if cfg.solver.model == "optical"
             else {"thread.line_darkness": min(255.0, cfg.thread.line_darkness * scale)})
    base_cfg = cfg.override({**tuned, "solver.checkpoint_every": 0, "solver.refine": False})
    flat = np.ones_like(target, np.float32)
    with _progress() as bar:
        task = bar.add_task("baseline", total=base_cfg.solver.max_lines, info="")
        result = solve(base_cfg, target, flat, hard,
                       on_step=lambda n, g, m: bar.update(task, completed=n, info=f"{m:6.1f} m"))
    density = rd.render_lines(cfg, result.lines)
    full = rd.finish(cfg, density)
    view = rd.view_from(cfg, full, min(cfg.render.view_distances_m),
                        cfg.geometry.ring_inner_mm / full.shape[0])
    size = target.shape[0]
    near = cv2.resize(view, (size, size), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(job_dir / "baseline_1m.png"), near)
    return {
        "ssim": round(metrics(near, target, np.ones_like(target, bool))[1], 4),
        "wmse": round(va.weighted_mse(near, target, weights), 2),
        "meters": round(result.meters, 2),
        "lines": result.n_lines,
    }


def _do_validate(cfg: Config, job: str, job_dir: Path, result_like, render_result,
                 target, weights, image_hash: str,
                 baseline: dict[str, float] | None) -> va.Report:
    report = va.build_report(cfg, job, image_hash, result_like, render_result, target,
                             weights, baseline)
    counts = va.nail_usage(result_like.path, cfg.geometry.nails)
    va.nail_histogram_figure(counts, cfg.validation.max_per_nail,
                             job_dir / "nails_histogram.png")
    va.write_report(report, cfg, job_dir)

    table = Table(show_header=True, header_style="bold")
    table.add_column("")
    table.add_column("comprobacion")
    table.add_column("detalle", overflow="fold")
    for check in report.checks:
        table.add_row("[green]ok[/]" if check.ok else "[red]FALLO[/]", check.name, check.detail)
    console.print(table)
    return report


@app.command()
def validate(config: Optional[Path] = CONFIG_OPT, job: str = JOB_OPT, out: Path = OUT_OPT,
             set_: Optional[list[str]] = SET_OPT, cache_disk: bool = CACHE_OPT,
             baseline: Optional[bool] = typer.Option(None, "--baseline/--no-baseline")):
    """Calcula metricas, comprueba la pieza y escribe report.md/report.json."""
    cfg = _load_config(config, set_)
    if baseline is not None:
        cfg = cfg.override({"validation.baseline": baseline})
    job_dir = _job_dir(out, job)
    console.rule(f"[bold]validate · {job}")
    target, weights = _load_target(job_dir)
    data = _load_solution(job_dir)
    path = data["path"]
    lines = [(path[i], path[i + 1]) for i in range(len(path) - 1)]

    with _progress() as bar:
        task = bar.add_task("render de validacion", total=len(lines), info="")
        render_result = rd.render_all(cfg, lines, progress=lambda n: bar.update(task, completed=n))

    baseline_metrics = None
    if cfg.validation.baseline:
        cache = _cache(cfg, cache_disk)
        baseline_metrics = _baseline_metrics(cfg, target, weights, cache, job_dir)

    stub = _ResultStub(path, data)
    report = _do_validate(cfg, job, job_dir, stub, render_result, target, weights,
                          data.get("image_hash", "-"), baseline_metrics)
    console.print(f"[green]listo[/] -> {job_dir / 'report.md'}")
    raise typer.Exit(0 if report.ok else 1)


class _ResultStub:
    """Adaptador minimo para reutilizar `build_report` desde datos en disco."""

    def __init__(self, path: list[int], data: dict):
        self.path = path
        self.meters = data.get("meters", 0.0)
        self.stop_reason = data.get("stop_reason", "-")
        self.refined = data.get("refined", 0)
        self.seconds = data.get("seconds", 0.0)
        self._knee = {int(k): int(v) for k, v in data.get("knee", {}).items()}

    def knee(self, pct: float) -> int:
        return self._knee.get(int(pct), 0)

    @property
    def lines(self) -> list[tuple[int, int]]:
        return [(self.path[i], self.path[i + 1]) for i in range(len(self.path) - 1)]


# ---------------------------------------------------------------------------
# export
# ---------------------------------------------------------------------------


def _do_export(cfg: Config, job: str, job_dir: Path, path: list[int], image_hash: str,
               facts: list[tuple[str, str]], goal: Optional[int] = None) -> None:
    steps = ex.build_steps(cfg, path)
    ex.write_sequence(cfg, path, steps, job_dir, image_hash)
    render_png = job_dir / f"render_{min(cfg.render.view_distances_m):g}m.png"
    if not render_png.exists():
        render_png = job_dir / f"render_{cfg.render.dpi}dpi.png"
    pdf = ex.write_pdf(cfg, job, path, steps, job_dir, render_png, facts,
                       on_note=lambda msg: console.print(f"  [yellow]{msg}[/]"))
    guide = gd.write_guide(cfg, job, path, steps, job_dir, image_hash, goal)
    console.print(f"  secuencia ({len(steps)} pasos), csv, json, "
                  f"{pdf.name} ({(pdf.stat().st_size / 1024):.0f} kB) y {guide.name} "
                  f"(guia manos libres: abrela con `stringart guide -j {job}`)")
    if cfg.export.tts != "none":
        with _progress() as bar:
            task = bar.add_task("audio", total=len(steps), info=cfg.export.tts)
            files = ex.write_audio(
                cfg, steps, job_dir,
                progress=lambda n: bar.update(task, completed=n),
                on_note=lambda msg: bar.console.print(f"  [yellow]{msg}[/]"))
        console.print(f"  audio: {len(files)} bloques en {job_dir / 'audio'}")


@app.command()
def export(config: Optional[Path] = CONFIG_OPT, job: str = JOB_OPT, out: Path = OUT_OPT,
           set_: Optional[list[str]] = SET_OPT,
           audio: Optional[str] = typer.Option(None, "--audio",
                                               help="none | pyttsx3 | gtts"),
           stop_at: Optional[int] = typer.Option(
               None, "--stop-at",
               help="Paso en el que la guia da la pieza por definida; el resto queda como opcional.")):
    """Genera secuencia, PDF de montaje, guia manos libres y (opcional) audio guiado."""
    cfg = _load_config(config, set_)
    if audio:
        cfg = cfg.override({"export.tts": audio})
    job_dir = _job_dir(out, job)
    console.rule(f"[bold]export · {job}")
    data = _load_solution(job_dir)
    report_file = job_dir / "report.json"
    report = json.loads(report_file.read_text(encoding="utf-8")) if report_file.exists() else {}
    facts = [
        ("Lineas", str(len(data["path"]) - 1)),
        ("Hilo necesario", f"{data['meters'] * (1 + cfg.validation.thread_margin):.0f} m"),
        ("Clavos", str(cfg.geometry.nails)),
        ("Diametro del aro", f"{cfg.geometry.ring_inner_mm:.0f} mm"),
        ("SSIM a 1 m", f"{report.get('ssim', float('nan')):.4f}" if report else "-"),
        ("Hash de configuracion", cfg.hash),
    ]
    n_lines = len(data["path"]) - 1
    if stop_at is not None and not 1 <= stop_at <= n_lines:
        raise typer.BadParameter(f"--stop-at debe estar entre 1 y {n_lines}")
    _do_export(cfg, job, job_dir, data["path"], data.get("image_hash", "-"), facts, stop_at)
    if stop_at is not None:
        console.print(f"  guia con meta en el paso {stop_at}: los {n_lines - stop_at} restantes quedan como opcionales")
    console.print(f"[green]listo[/] -> {job_dir}")


# ---------------------------------------------------------------------------
# all
# ---------------------------------------------------------------------------


@app.command(name="all")
def run_all(config: Optional[Path] = CONFIG_OPT, image: Path = IMAGE_OPT, job: str = JOB_OPT,
            out: Path = OUT_OPT, set_: Optional[list[str]] = SET_OPT,
            cache_disk: bool = CACHE_OPT,
            skip_prep: bool = typer.Option(False, "--skip-prep"),
            refine: bool = typer.Option(False, "--refine"),
            animate: bool = typer.Option(False, "--animate"),
            audio: Optional[str] = typer.Option(None, "--audio"),
            baseline: Optional[bool] = typer.Option(None, "--baseline/--no-baseline")):
    """Pipeline completo: prep -> solve -> render -> validate -> export."""
    overrides: dict = {}
    if refine:
        overrides["solver.refine"] = True
    if audio:
        overrides["export.tts"] = audio
    if animate:
        overrides["render.animate"] = True
    if baseline is not None:
        overrides["validation.baseline"] = baseline
    cfg = _load_config(config, set_).override(overrides)
    job_dir = _job_dir(out, job)
    cfg.save(job_dir / "config.yaml")
    image_hash = _file_hash(image)

    console.rule(f"[bold]1/5 prep · {job}")
    prep_result = _do_prep(cfg, image, job_dir, skip_prep)

    console.rule("[bold]2/5 solve")
    cache = _cache(cfg, cache_disk)
    result = _do_solve(cfg, prep_result.target, prep_result.weights, cache, job_dir)
    _save_solution(job_dir, cfg, result, image_hash)

    console.rule("[bold]3/5 render")
    render_result = _do_render(cfg, result.lines, job_dir, prep_result.target)
    if cfg.render.animate:
        with console.status("[cyan]generando animacion..."):
            ok = rd.animation(cfg, cache, result.lines, job_dir / "animation.mp4")
        console.print("  animacion lista" if ok else "  [yellow]sin codec mp4 disponible[/]")

    console.rule("[bold]4/5 validate")
    baseline_metrics = (_baseline_metrics(cfg, prep_result.target, prep_result.weights,
                                          cache, job_dir)
                        if cfg.validation.baseline else None)
    report = _do_validate(cfg, job, job_dir, result, render_result, prep_result.target,
                          prep_result.weights, image_hash, baseline_metrics)

    console.rule("[bold]5/5 export")
    facts = [
        ("Lineas", str(report.lines)),
        ("Hilo necesario", f"{report.meters_with_margin:.0f} m"),
        ("Clavos", str(cfg.geometry.nails)),
        ("Diametro del aro", f"{cfg.geometry.ring_inner_mm:.0f} mm"),
        ("SSIM a 1 m", f"{report.ssim:.4f}"),
        ("Hash de configuracion", cfg.hash),
    ]
    _do_export(cfg, job, job_dir, result.path, image_hash, facts)

    console.rule("[bold green]completado" if report.ok else "[bold red]con fallos")
    console.print(f"{job_dir}")
    raise typer.Exit(0 if report.ok else 1)


# ---------------------------------------------------------------------------
# audit: los ficheros de mesa son exactamente lo simulado
# ---------------------------------------------------------------------------


@app.command()
def audit(job: str = JOB_OPT, out: Path = OUT_OPT,
          pdf: Optional[Path] = typer.Option(None, "--pdf", help="PDF a comprobar (por defecto instructions.pdf)."),
          image: Optional[Path] = IMAGE_OPT):
    """Antes de bordar: cruza sequence.txt con solve.json, csv, json y PDF y re-renderiza.

    Sale con codigo != 0 si algo no cuadra. Pasa --image para verificar tambien
    el hash de la foto original.
    """
    job_dir = out / job
    if not (job_dir / "sequence.txt").exists():
        raise typer.BadParameter(f"no hay sequence.txt en {job_dir}; ejecuta `stringart export`")
    console.rule(f"[bold]audit · {job}")
    with console.status("[cyan]re-renderizando desde sequence.txt..."):
        result = ad.run_audit(job_dir, pdf, image)
    table = Table(show_header=True, header_style="bold")
    table.add_column("")
    table.add_column("comprobacion")
    table.add_column("detalle", overflow="fold")
    for check in result.checks:
        table.add_row("[green]ok[/]" if check.ok else "[red]FALLO[/]", check.name, check.detail)
    console.print(table)
    verdict = "[bold green]coherente: lo que se borda es lo que se simulo" if result.ok         else "[bold red]HAY DISCREPANCIAS: no bordes con estos ficheros"
    console.print(f"{verdict}[/] · {result.lines} lineas · {result.meters:.1f} m")
    raise typer.Exit(0 if result.ok else 1)


# ---------------------------------------------------------------------------
# preview: audicion de varias fotos candidatas
# ---------------------------------------------------------------------------


@app.command()
def preview(config: Optional[Path] = CONFIG_OPT, image: Path = IMAGE_OPT,
            job: str = typer.Option("audicion", "--job", "-j"), out: Path = OUT_OPT,
            set_: Optional[list[str]] = SET_OPT,
            work_px: int = typer.Option(700, "--work-px",
                                        help="Resolucion reducida: rapido y representativo."),
            max_lines: int = typer.Option(2200, "--lines"),
            overrides: Optional[Path] = typer.Option(
                None, "--overrides",
                help="YAML {fichero: {clave.con.puntos: valor}} con ajustes por foto.")):
    """Puntua y simula varias fotos candidatas para elegir cual bordar.

    `--image` acepta un fichero o una carpeta. Genera `audicion.png` con una fila
    por foto (recorte, objetivo y simulacion a 3 m) y `audicion.md` con las
    medidas de cada una y por que puntua lo que puntua.
    """
    cfg = _load_config(config, set_).override({
        "geometry.work_px": work_px, "solver.max_lines": max_lines,
        "solver.checkpoint_every": 0, "prep.crop": "face",
    })
    job_dir = _job_dir(out, job)
    console.rule(f"[bold]preview · {job}")

    images = au.collect_images(image)
    if not images:
        raise typer.BadParameter(f"no hay imagenes en {image}")
    per_photo = au.load_overrides(overrides)
    unknown = set(per_photo) - {p.name for p in images}
    if unknown:
        raise typer.BadParameter(f"overrides para ficheros que no existen: {sorted(unknown)}")
    console.print(f"  {len(images)} candidata(s) · {work_px} px · hasta {max_lines} lineas")
    cache = _cache(cfg, False)
    sigma = rd.acuity_sigma_px(max(cfg.render.view_distances_m), cfg.geometry.mm_per_px)

    rows, scores, line_counts = [], [], {}
    for path in images:
        photo_cfg = cfg.override(per_photo[path.name]) if path.name in per_photo else cfg
        try:
            prep_result = pp.run_prep(path, photo_cfg)
        except (ValueError, FileNotFoundError) as exc:
            console.print(f"  [red]{path.name}: {exc}[/]")
            continue
        score = au.diagnose(path.name, prep_result, work_px)
        with _progress() as bar:
            task = bar.add_task(path.name[:22], total=max_lines, info="")
            result = solve(photo_cfg, prep_result.target, prep_result.weights, cache,
                           on_step=lambda n, g, m, t=task: bar.update(t, completed=n,
                                                                   info=f"{m:6.1f} m"))
        line_counts[path.name] = result.n_lines
        rows.append((score, prep_result.original, prep_result.target, result.sim))
        scores.append(score)
        console.print(f"  [bold]{score.score:5.0f}/100[/] · {path.name} · "
                      f"{result.n_lines} lineas · {result.meters:.0f} m")
        for note in score.notes:
            console.print(f"      [yellow]{note}[/]")

    if not scores:
        raise typer.Exit(1)
    au.contact_sheet(rows, job_dir / "audicion.png", sigma)
    au.ranking_sheet(rows, job_dir / "audicion_ranking.png", sigma)
    au.write_audition(scores, cfg, job_dir / "audicion.md", line_counts)

    table = Table(title="Audicion", header_style="bold")
    for col in ("foto", "nota", "cara/aro", "rostro plano", "nitidez", "negro pleno"):
        table.add_column(col, justify="right")
    for s in sorted(scores, key=lambda x: -x.score):
        table.add_row(s.name, f"{s.score:.0f}", f"{s.face_fill:.0%}" if s.face_found else "-",
                      f"{s.flat_pct:.0%}", f"{s.sharpness:.1f}", f"{s.black_pct:.0%}")
    console.print(table)
    console.print(f"[green]listo[/] -> {job_dir}: audicion_ranking.png (para elegir), "
                  "audicion.png (detalle) y audicion.md")


# ---------------------------------------------------------------------------
# guide: sirve guia.html desde localhost, donde el permiso del microfono se recuerda
# ---------------------------------------------------------------------------


@app.command()
def guide(job: str = JOB_OPT, out: Path = OUT_OPT,
          port: int = typer.Option(8765, "--port"),
          open_browser: bool = typer.Option(True, "--open/--no-open",
                                            help="Abrir el navegador por defecto.")):
    """Abre la guia manos libres en el navegador desde http://127.0.0.1.

    Chrome y Edge no recuerdan el permiso del microfono en ficheros abiertos
    desde el disco (file://) y lo deniegan cuando el reconocedor se reinicia.
    Servida desde localhost, el permiso se concede una vez y se queda.
    Ctrl+C para cerrar.
    """
    job_dir = out / job
    if not (job_dir / gd.GUIDE_NAME).exists():
        raise typer.BadParameter(f"no hay {gd.GUIDE_NAME} en {job_dir}; ejecuta `stringart export`")
    try:
        server, url = gd.serve_guide(job_dir, port)
    except OSError as exc:
        raise typer.BadParameter(f"no se puede abrir el puerto {port}: {exc}; "
                                 "prueba --port 8766") from exc
    console.rule(f"[bold]guide · {job}")
    console.print(f"  guia en [bold]{url}[/]  ·  Ctrl+C para cerrar")
    console.print("  di [bold]siguiente[/], [bold]ya[/] o [bold]listo[/] para avanzar; "
                  "[bold]atrás[/]; [bold]para[/] / [bold]continuar[/]; [bold]repite[/]")
    if open_browser:
        used = gd.open_guide(url)
        if used == "navegador por defecto":
            console.print("  [yellow]no encuentro Edge ni Chrome: se abre el navegador por defecto. "
                          "Si no reconoce voz, copia la direccion de arriba en Edge o Chrome.[/]")
        else:
            console.print(f"  abierto en {used}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    console.print("[green]cerrado[/]")


# ---------------------------------------------------------------------------
# app: mini-app local en el navegador
# ---------------------------------------------------------------------------


@app.command(name="app")
def app_cmd(out: Path = OUT_OPT,
            port: int = typer.Option(8770, "--port"),
            open_browser: bool = typer.Option(True, "--open/--no-open",
                                              help="Abrir el navegador por defecto.")):
    """Mini-app en el navegador: foto, tamano del aro, vista previa, densidad y exportacion."""
    import webbrowser

    from .webapp import make_server

    try:
        server, url = make_server(out, port)
    except OSError as exc:
        raise typer.BadParameter(f"no se puede abrir el puerto {port}: {exc}; "
                                 "prueba --port 8771") from exc
    console.rule("[bold]stringart · mini-app")
    console.print(f"  abierta en [bold]{url}[/]  ·  las piezas se exportan a {out.resolve()}")
    console.print("  Ctrl+C para cerrar")
    if open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    console.print("[green]cerrada[/]")


@app.command()
def suggest(diameter: float = typer.Option(..., "--diameter", "-d",
                                           help="Diametro del circulo de clavos, en mm."),
            nails: Optional[int] = typer.Option(None, "--nails", "-n"),
            thread: Optional[float] = typer.Option(None, "--thread", "-t", help="mm"),
            coverage: float = typer.Option(0.85, "--coverage",
                                           help="Capas medias de hilo (0,85 = recomendado).")):
    """Clavos, grosor de hilo y densidad recomendados para un aro."""
    from . import suggest as sg

    try:
        s = sg.suggest(diameter, nails, thread, coverage)
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc
    table = Table(title=f"Aro de {diameter:g} mm", header_style="bold", show_header=False)
    table.add_column(style="dim")
    table.add_column(justify="right")
    for label, value in (
        ("clavos", f"{s.nails}  (uno cada {s.spacing_mm:.2f} mm)"),
        ("grosor de hilo", f"{s.thread_mm:.2f} mm"),
        ("densidad", f"{s.lines} lineas  ({s.coverage:.2f} capas de hilo)"),
        ("hilo", f"{s.meters:.0f} m en la pieza  ·  comprar {s.meters_to_buy:.0f} m"),
        ("tiempo", f"{s.hours:.1f} h a {sg.SECONDS_PER_LINE:g} s por linea"),
        ("separacion minima entre clavos de una cuerda", str(s.min_gap)),
    ):
        table.add_row(label, value)
    console.print(table)
    console.print("  [dim]todo es editable en `stringart app`; la densidad se elige mirando la vista "
                  "previa a 3 m[/]")


# ---------------------------------------------------------------------------
# sweep
# ---------------------------------------------------------------------------


@app.command()
def sweep(config: Optional[Path] = CONFIG_OPT, job: str = JOB_OPT, out: Path = OUT_OPT,
          set_: Optional[list[str]] = SET_OPT, cache_disk: bool = CACHE_OPT,
          max_lines: str = typer.Option("3000,3500,4000,4500", "--max-lines"),
          darkness: str = typer.Option("30,40,50", "--darkness"),
          tag: str = typer.Option("", "--tag",
                                  help="Sufijo para no pisar barridos anteriores.")):
    """Barrido de max_lines x line_darkness con tabla de SSIM y metros de hilo.

    El greedy es consistente por prefijos: la solucion de N lineas es el prefijo
    de la de M > N lineas con la misma configuracion, asi que basta con resolver
    una vez por valor de `line_darkness` y evaluar los prefijos.
    """
    cfg = _load_config(config, set_)
    job_dir = _job_dir(out, job)
    console.rule(f"[bold]sweep · {job}")
    target, weights = _load_target(job_dir)
    cache = _cache(cfg, cache_disk)

    lines_grid = sorted(int(v) for v in max_lines.split(","))
    dark_grid = [float(v) for v in darkness.split(",")]
    rows = []

    for dark in dark_grid:
        run_cfg = cfg.override({
            "thread.line_darkness": dark,
            "solver.max_lines": max(lines_grid),
            "solver.min_gain": 0.0,
            "solver.checkpoint_every": 0,
            "solver.refine": False,
        })
        with _progress() as bar:
            task = bar.add_task(f"darkness {dark:g}", total=max(lines_grid), info="")
            result = solve(run_cfg, target, weights, cache,
                           on_step=lambda n, g, m, t=task: bar.update(t, completed=n,
                                                                   info=f"{m:6.1f} m"))
        for n in lines_grid:
            if n > result.n_lines:
                continue
            sub = result.lines[:n]
            density = rd.render_lines(run_cfg, sub)
            full = rd.finish(run_cfg, density)
            view = rd.view_from(run_cfg, full, min(cfg.render.view_distances_m),
                                cfg.geometry.ring_inner_mm / full.shape[0])
            near = cv2.resize(view, target.shape[::-1], interpolation=cv2.INTER_AREA)
            mse, ssim_v = metrics(near, target, np.ones_like(target, bool))
            meters = sum(float(cache.length[cache.slot(i, j)]) for i, j in sub) \
                * cfg.geometry.mm_per_px / 1000.0
            rows.append({"model": cfg.solver.model, "line_darkness": dark, "max_lines": n,
                         "ssim": round(ssim_v, 4), "mse": round(mse, 1),
                         "meters": round(meters, 1),
                         "hours": round(n * 6.5 / 3600, 1)})
            console.print(f"  darkness {dark:>4g} · {n:>5} lineas · SSIM {ssim_v:.4f} · "
                          f"MSE {mse:7.1f} · {meters:6.1f} m")

    best = max(rows, key=lambda r: r["ssim"])
    table = Table(title="Barrido", header_style="bold")
    for col in ("line_darkness", "max_lines", "SSIM", "MSE", "hilo (m)"):
        table.add_column(col, justify="right")
    for r in rows:
        mark = "[bold green]" if r is best else ""
        table.add_row(f"{mark}{r['line_darkness']:g}", f"{mark}{r['max_lines']}",
                      f"{mark}{r['ssim']:.4f}", f"{mark}{r['mse']:.1f}",
                      f"{mark}{r['meters']:.1f}")
    console.print(table)

    stem = f"sweep_{tag}" if tag else "sweep"
    (job_dir / f"{stem}.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    with (job_dir / f"{stem}.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    _sweep_figure(rows, job_dir / f"{stem}.png")
    _sweep_markdown(rows, best, cfg, job_dir / f"{stem}.md")
    console.print(f"[green]listo[/] -> {job_dir / (stem + '.csv')} · mejor SSIM: "
                  f"darkness {best['line_darkness']:g}, {best['max_lines']} lineas "
                  f"({best['ssim']:.4f}, {best['meters']:.0f} m)")


def _sweep_markdown(rows: list[dict], best: dict, cfg: Config, path: Path) -> None:
    lines = [
        "# Barrido de parametros",
        "",
        f"Modelo: `{cfg.solver.model}` · trabajo `{path.parent.name}` · "
        f"hash de configuracion `{cfg.hash}`",
        "",
        "Horas estimadas a 6,5 s por linea (ritmo realista bordando a mano).",
        "",
        "| modelo | line_darkness | max_lines | SSIM | MSE | hilo (m) | horas |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        mark = "  <- mejor SSIM" if r is best else ""
        lines.append(
            f"| {r['model']} | {r['line_darkness']:g} | {r['max_lines']} | {r['ssim']:.4f} "
            f"| {r['mse']:.0f} | {r['meters']:.0f} | {r['hours']:.1f} |{mark}"
        )
    lines += ["", f"Mejor SSIM: line_darkness {best['line_darkness']:g}, "
                  f"{best['max_lines']} lineas ({best['ssim']:.4f}, {best['meters']:.0f} m)."]
    if cfg.solver.model == "optical":
        lines += ["", "Con `solver.model = optical` el parametro `line_darkness` no interviene: "
                      "la oscuridad de cada pasada la fija la fisica del hilo."]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _sweep_figure(rows: list[dict], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    for dark in sorted({r["line_darkness"] for r in rows}):
        sub = [r for r in rows if r["line_darkness"] == dark]
        axes[0].plot([r["max_lines"] for r in sub], [r["ssim"] for r in sub],
                     marker="o", label=f"darkness {dark:g}")
        axes[1].plot([r["meters"] for r in sub], [r["ssim"] for r in sub],
                     marker="o", label=f"darkness {dark:g}")
    axes[0].set_xlabel("lineas")
    axes[0].set_ylabel("SSIM")
    axes[0].set_title("Calidad vs numero de lineas")
    axes[1].set_xlabel("hilo (m)")
    axes[1].set_ylabel("SSIM")
    axes[1].set_title("Calidad vs hilo consumido")
    for ax in axes:
        ax.grid(alpha=0.25)
        ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=130, facecolor="white")
    plt.close(fig)


def main() -> None:  # pragma: no cover
    try:
        app()
    except KeyboardInterrupt:
        console.print("[yellow]interrumpido[/]")
        sys.exit(130)


if __name__ == "__main__":  # pragma: no cover
    main()
