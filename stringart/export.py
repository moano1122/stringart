"""Exportacion: secuencia, PDF de montaje con plantilla 1:1 y audio guiado."""

from __future__ import annotations

import csv
import math
import json
import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from reportlab.lib.pagesizes import A3, A4, landscape
from reportlab.lib.units import mm
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas as pdfcanvas

from .config import Config
from .geometry import nail_positions_mm

GREY = (0.45, 0.45, 0.45)


@dataclass(slots=True)
class Step:
    index: int
    frm: int
    to: int
    length_mm: float
    cumulative_m: float


def build_steps(cfg: Config, path: list[int]) -> list[Step]:
    pos = nail_positions_mm(cfg.geometry)
    wrap = np.pi * cfg.geometry.nail_diameter_mm / 2.0      # media vuelta por clavo
    steps, total = [], 0.0
    for k in range(len(path) - 1):
        i, j = path[k], path[k + 1]
        length = float(np.hypot(*(pos[i] - pos[j]))) + wrap
        total += length
        steps.append(Step(k + 1, i, j, round(length, 1), round(total / 1000.0, 3)))
    return steps


# ---------------------------------------------------------------------------
# Ficheros de secuencia
# ---------------------------------------------------------------------------


def write_sequence(cfg: Config, path: list[int], steps: list[Step], out_dir: Path,
                   image_hash: str, extra: dict | None = None) -> None:
    (out_dir / "sequence.txt").write_text(
        "\n".join(str(n) for n in path) + "\n", encoding="utf-8")

    with (out_dir / "sequence.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["paso", "desde", "hasta", "longitud_mm", "acumulado_m"])
        for s in steps:
            writer.writerow([s.index, s.frm, s.to, f"{s.length_mm:.1f}", f"{s.cumulative_m:.3f}"])

    payload = {
        "version": 1,
        "config_hash": cfg.hash,
        "image_hash": image_hash,
        "geometry": cfg.geometry.model_dump(mode="json"),
        "thread": cfg.thread.model_dump(mode="json"),
        "solver": cfg.solver.model_dump(mode="json"),
        "n_lines": len(steps),
        "total_m": steps[-1].cumulative_m if steps else 0.0,
        "path": path,
        **(extra or {}),
    }
    (out_dir / "sequence.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


# ---------------------------------------------------------------------------
# PDF de instrucciones
# ---------------------------------------------------------------------------


def _cover(c: pdfcanvas.Canvas, cfg: Config, title: str, render_png: Path,
           facts: list[tuple[str, str]]) -> None:
    w, h = A4
    c.setPageSize(A4)
    c.setFont("Helvetica-Bold", 26)
    c.drawCentredString(w / 2, h - 32 * mm, title)
    c.setFont("Helvetica", 11)
    c.setFillColorRGB(*GREY)
    c.drawCentredString(w / 2, h - 40 * mm,
                        f"{cfg.geometry.nails} clavos · aro de {cfg.geometry.ring_inner_mm:.0f} mm"
                        f" · hilo de {cfg.thread.diameter_mm:.2f} mm")
    c.setFillColorRGB(0, 0, 0)

    if render_png.exists():
        side = 118 * mm
        c.drawImage(ImageReader(str(render_png)), (w - side) / 2, h - 52 * mm - side,
                    side, side, mask=None)

    y = h - 60 * mm - 118 * mm
    c.setFont("Helvetica-Bold", 12)
    c.drawString(24 * mm, y, "Resumen")
    y -= 7 * mm
    c.setFont("Helvetica", 10.5)
    for label, value in facts:
        c.drawString(26 * mm, y, label)
        c.drawRightString(w - 24 * mm, y, value)
        c.setStrokeColorRGB(0.88, 0.88, 0.88)
        c.line(26 * mm, y - 1.8 * mm, w - 24 * mm, y - 1.8 * mm)
        y -= 6.4 * mm
    c.showPage()


def _how_to(c: pdfcanvas.Canvas, cfg: Config, start_nail: int, meters: float) -> None:
    w, h = A4
    c.setPageSize(A4)
    c.setFont("Helvetica-Bold", 18)
    c.drawString(24 * mm, h - 28 * mm, "Como montarlo")
    lines = [
        ("Material", [
            f"Aro de {cfg.geometry.ring_inner_mm:.0f} mm de diametro interior "
            f"({cfg.geometry.ring_outer_mm:.0f} mm exterior).",
            f"{cfg.geometry.nails} clavos finos (unos {cfg.geometry.nail_diameter_mm:.1f} mm de "
            f"grosor y 15-20 mm de largo), uno cada "
            f"{math.pi * cfg.geometry.ring_inner_mm / cfg.geometry.nails:.1f} mm sobre el circulo.",
            f"Hilo de poliester negro de {cfg.thread.diameter_mm:.2f} mm: "
            f"{meters * (1 + cfg.validation.thread_margin):.0f} m "
            f"(la pieza usa {meters:.0f} m; el resto es margen).",
            "Fondo blanco mate.",
        ]),
        ("Preparacion del aro", [
            f"Imprime las {len(template_tiles(cfg.geometry))} hojas A3 de la plantilla al 100 % "
            "(sin ajustar a pagina).",
            "Comprueba la regla de 100 mm impresa antes de taladrar: debe medir 100 mm exactos.",
            "Superpon las hojas haciendo coincidir las lineas rojas de union y sus cruces, "
            "recorta el sobrante y pega la plantilla sobre el aro.",
            "El clavo 0 queda arriba, a las 12 en punto; la numeracion avanza en sentido "
            f"{'horario' if cfg.geometry.clockwise else 'antihorario'}.",
        ]),
        ("Bordado", [
            f"Ata el hilo en el clavo {start_nail}.",
            "Sigue la lista: cada numero es el siguiente clavo. Rodea el clavo y continua.",
            "Manten una tension constante y suave; el hilo no debe deformar el aro.",
            "Marca cada casilla al completarla. Si te pierdes, el ultimo numero marcado "
            "te dice donde estas.",
            "Cada bloque son 100 pasos: es un buen punto para descansar y comparar con la "
            "imagen de la portada.",
        ]),
        ("Al terminar", [
            "Remata con un par de nudos en el ultimo clavo y recorta el sobrante.",
            "Mira la pieza desde 2-3 m: es la distancia para la que esta calculada.",
        ]),
    ]
    y = h - 42 * mm
    for title, items in lines:
        c.setFont("Helvetica-Bold", 12)
        c.drawString(24 * mm, y, title)
        y -= 6.5 * mm
        c.setFont("Helvetica", 10)
        for item in items:
            for chunk in _wrap(item, 92):
                c.drawString(28 * mm, y, chunk)
                y -= 5.0 * mm
        y -= 3.5 * mm
    c.showPage()


def _wrap(text: str, width: int) -> list[str]:
    out, line = [], ""
    for word in text.split():
        if len(line) + len(word) + 1 > width:
            out.append(line)
            line = word
        else:
            line = f"{line} {word}".strip()
    if line:
        out.append(line)
    return out


def _ruler(c: pdfcanvas.Canvas, x: float, y: float) -> None:
    c.setStrokeColorRGB(0, 0, 0)
    c.setLineWidth(0.4)
    c.line(x, y, x + 100 * mm, y)
    for k in range(11):
        tick = 3 * mm if k % 5 else 5 * mm
        c.line(x + k * 10 * mm, y, x + k * 10 * mm, y + tick)
    c.setFont("Helvetica", 7)
    c.drawString(x, y - 4 * mm, "control de escala: esta regla mide 100 mm exactos (imprimir al 100 %)")


def nail_positions_paper(g) -> np.ndarray:
    """(N, 2) posiciones de los clavos sobre el papel, en mm: x a la derecha, y ARRIBA.

    La imagen y el solver usan y hacia abajo; el PDF, y hacia arriba. Este es
    el unico sitio donde se cambia de convencion, y esta testeado contra la
    geometria del solver: si alguien lo toca mal, la pieza sale en espejo.
    """
    pos = nail_positions_mm(g).copy()
    pos[:, 1] = -pos[:, 1]
    return pos


# Hoja A3 apaisada, en mm: zona dibujable entre margenes, cabecera y pie (regla).
SHEET_W, SHEET_H = 420.0, 297.0
SHEET_MARGIN, SHEET_HEADER, SHEET_FOOTER = 12.0, 24.0, 22.0
TILE_OVERLAP = 15.0         # mm minimos que se solapan dos hojas vecinas
LABEL_RADIUS = 10.0         # los numeros van a r + 10 mm


@dataclass(slots=True)
class Tile:
    """Ventana de la plantilla (coordenadas del aro, mm, y hacia arriba) en una hoja."""

    row: int
    col: int
    rows: int
    cols: int
    x0: float
    y0: float
    w: float
    h: float


def _spread(lo: float, span: float, window: float, n: int) -> list[float]:
    """Origen de n ventanas de tamano `window` que cubren [lo, lo + span] solapandose."""
    if n == 1:
        return [lo + (span - window) / 2]
    step = (span - window) / (n - 1)
    return [lo + k * step for k in range(n)]


def template_tiles(g) -> list[Tile]:
    """Reparto de la plantilla 1:1 en hojas A3: 2 hojas para 350 mm, mas si el aro crece."""
    half = g.ring_inner_mm / 2 + LABEL_RADIUS + 6.0
    span = 2 * half
    w = SHEET_W - 2 * SHEET_MARGIN
    h = SHEET_H - SHEET_HEADER - SHEET_FOOTER
    cols = 1 if span <= w else math.ceil((span - TILE_OVERLAP) / (w - TILE_OVERLAP))
    rows = 1 if span <= h else math.ceil((span - TILE_OVERLAP) / (h - TILE_OVERLAP))
    xs = _spread(-half, span, w, cols)
    ys = _spread(-half, span, h, rows)[::-1]           # la fila 1 es la de arriba
    return [Tile(r, c, rows, cols, xs[c], ys[r], w, h) for r in range(rows) for c in range(cols)]


def _seams(tiles: list[Tile]) -> tuple[list[float], list[float]]:
    """Centro de cada franja de solape: lineas de union verticales (x) y horizontales (y)."""
    t0 = tiles[0]
    xs = sorted({t.x0 for t in tiles})
    ys = sorted({t.y0 for t in tiles})
    vx = [(xs[k + 1] + xs[k] + t0.w) / 2 for k in range(len(xs) - 1)]
    hy = [(ys[k + 1] + ys[k] + t0.h) / 2 for k in range(len(ys) - 1)]
    return vx, hy


def _mini_map(c: pdfcanvas.Canvas, tile: Tile, right: float, top: float) -> None:
    """Esquema de la cuadricula de hojas con la actual rellena, en la cabecera."""
    cell = 4.5 * mm
    x0 = right - tile.cols * cell
    for r in range(tile.rows):
        for k in range(tile.cols):
            mine = (r, k) == (tile.row, tile.col)
            c.setFillColorRGB(*((0.2, 0.2, 0.2) if mine else (1, 1, 1)))
            c.rect(x0 + k * cell, top - (r + 1) * cell, cell, cell, stroke=1, fill=1)
    c.setFillColorRGB(0, 0, 0)


def _template_pages(c: pdfcanvas.Canvas, cfg: Config) -> None:
    """Plantilla del aro a escala 1:1 repartida en hojas A3 apaisadas que se solapan."""
    g = cfg.geometry
    pos = nail_positions_paper(g)
    r_in, r_out = g.ring_inner_mm / 2, g.ring_outer_mm / 2
    tiles = template_tiles(g)
    seam_x, seam_y = _seams(tiles)
    half = g.ring_inner_mm / 2 + LABEL_RADIUS + 6.0
    page = landscape(A3)
    pw, ph = page
    every = cfg.export.nail_label_every

    for n, tile in enumerate(tiles, start=1):
        c.setPageSize(page)
        where = (f"fila {tile.row + 1} de {tile.rows}" if tile.cols == 1 else
                 f"fila {tile.row + 1} de {tile.rows}, columna {tile.col + 1} de {tile.cols}")
        c.setFont("Helvetica-Bold", 13)
        c.drawString(14 * mm, ph - 12 * mm,
                     f"Plantilla del aro 1:1 - hoja {n} de {len(tiles)} ({where})")
        c.setFont("Helvetica", 8.5)
        c.setFillColorRGB(*GREY)
        c.drawString(14 * mm, ph - 17 * mm,
                     f"{g.nails} clavos sobre un circulo de {g.ring_inner_mm:.0f} mm, uno cada "
                     f"{math.pi * g.ring_inner_mm / g.nails:.2f} mm. Superpon las hojas haciendo "
                     "coincidir las lineas rojas de union y sus cruces; recorta el sobrante.")
        c.setFillColorRGB(0, 0, 0)
        if len(tiles) > 1:
            c.setLineWidth(0.4)
            _mini_map(c, tile, pw - 14 * mm, ph - 8 * mm)

        c.saveState()
        # el origen del aro queda donde toca para que la ventana de la hoja caiga en
        # la zona dibujable; todo lo que se salga se recorta
        c.translate((SHEET_MARGIN - tile.x0) * mm, (SHEET_FOOTER - tile.y0) * mm)
        clip = c.beginPath()
        clip.rect(tile.x0 * mm, tile.y0 * mm, tile.w * mm, tile.h * mm)
        c.clipPath(clip, stroke=0, fill=0)

        c.setLineWidth(0.5)
        c.circle(0, 0, r_in * mm, stroke=1, fill=0)
        c.setDash(3, 3)
        c.setStrokeColorRGB(0.6, 0.6, 0.6)
        c.circle(0, 0, r_out * mm, stroke=1, fill=0)
        c.setDash()
        c.setStrokeColorRGB(0, 0, 0)

        c.setLineWidth(0.4)                            # cruz de centro
        c.line(-8 * mm, 0, 8 * mm, 0)
        c.line(0, -8 * mm, 0, 8 * mm)

        # lineas de union, con cruces de registro cada 60 mm: aparecen igual en las
        # dos hojas que comparten la franja
        c.setStrokeColorRGB(0.75, 0.2, 0.2)
        marks = [v for v in range(-int(half // 60) * 60, int(half) + 1, 60)]
        for y in seam_y:
            c.setDash(6, 3)
            c.line(-half * mm, y * mm, half * mm, y * mm)
            c.setDash()
            for x in marks:
                c.line(x * mm, (y - 3) * mm, x * mm, (y + 3) * mm)
                c.circle(x * mm, y * mm, 1.6 * mm, stroke=1, fill=0)
        for x in seam_x:
            c.setDash(6, 3)
            c.line(x * mm, -half * mm, x * mm, half * mm)
            c.setDash()
            for y in marks:
                c.line((x - 3) * mm, y * mm, (x + 3) * mm, y * mm)
                c.circle(x * mm, y * mm, 1.6 * mm, stroke=1, fill=0)
        c.setStrokeColorRGB(0, 0, 0)

        for i, (x_mm, y_mm) in enumerate(pos):         # y ya viene hacia arriba
            ux, uy = x_mm / r_in, y_mm / r_in          # direccion radial unitaria
            # el ultimo multiplo puede caer pegado al clavo 0: se omite su numero
            major = i % every == 0 and (g.nails - i) * 2 >= every
            inner, outer = (r_in - 3.5), (r_in + (5.5 if major else 2.5))
            c.setLineWidth(0.6 if major else 0.3)
            c.line(ux * inner * mm, uy * inner * mm, ux * outer * mm, uy * outer * mm)
            c.circle(x_mm * mm, y_mm * mm, 0.5 * mm, stroke=0, fill=1)
            if major:
                c.setFont("Helvetica-Bold", 7.5)
                c.drawCentredString(ux * (r_in + LABEL_RADIUS) * mm,
                                    uy * (r_in + LABEL_RADIUS) * mm - 2.4, str(i))
        c.restoreState()
        _ruler(c, 14 * mm, 14 * mm)
        c.showPage()


def _sequence_pages(c: pdfcanvas.Canvas, cfg: Config, path: list[int], steps: list[Step],
                    per_block: int) -> None:
    w, h = A4
    cols, rows_per_col = 4, 50
    per_page = cols * rows_per_col
    total = len(steps)
    page_no = 0

    for start in range(0, total, per_page):
        c.setPageSize(A4)
        page_no += 1
        chunk = steps[start:start + per_page]
        c.setFont("Helvetica-Bold", 12)
        c.drawString(14 * mm, h - 15 * mm,
                     f"Secuencia - pasos {chunk[0].index} a {chunk[-1].index}")
        c.setFont("Helvetica", 8)
        c.setFillColorRGB(*GREY)
        c.drawRightString(w - 14 * mm, h - 15 * mm,
                          f"hilo acumulado al final de la pagina: {chunk[-1].cumulative_m:.1f} m")
        c.setFillColorRGB(0, 0, 0)

        col_w = (w - 24 * mm) / cols
        top = h - 24 * mm
        row_h = (top - 14 * mm) / rows_per_col
        for n, step in enumerate(chunk):
            col, row = divmod(n, rows_per_col)
            x = 14 * mm + col * col_w
            y = top - row * row_h
            if step.index % per_block == 1 or per_block == 1:
                c.setFillColorRGB(0.93, 0.93, 0.93)
                c.rect(x - 1.5 * mm, y - 1.2 * mm, col_w - 3 * mm, row_h, stroke=0, fill=1)
                c.setFillColorRGB(0, 0, 0)
            c.setLineWidth(0.35)
            c.rect(x, y, 2.6 * mm, 2.6 * mm, stroke=1, fill=0)
            c.setFont("Helvetica", 6.6)
            c.setFillColorRGB(*GREY)
            c.drawString(x + 4 * mm, y + 0.4 * mm, f"{step.index:>4}")
            # origen en gris: si te pierdes, confirma en que clavo deberias estar
            c.drawString(x + 12.5 * mm, y + 0.4 * mm, f"{step.frm:>3} >")
            c.setFillColorRGB(0, 0, 0)
            c.setFont("Helvetica-Bold", 8.2)
            c.drawString(x + 20.5 * mm, y + 0.3 * mm, f"{step.to:>3}")
        c.setFont("Helvetica", 7)
        c.setFillColorRGB(*GREY)
        c.drawCentredString(w / 2, 8 * mm,
                            f"pagina {page_no} · paso · desde > hasta · "
                            f"inicio en el clavo {path[0]}")
        c.setFillColorRGB(0, 0, 0)
        c.showPage()


def writable_target(preferred: Path, on_note=None) -> Path:
    """`preferred` si se puede escribir; si no, un nombre alternativo con aviso.

    En Windows un PDF abierto en un visor no se puede sobrescribir; abortar
    todo el pipeline por eso seria absurdo, y dejar el PDF viejo sin avisar,
    peligroso: se montaria una secuencia que no es la del informe.
    """
    try:
        with preferred.open("ab"):
            pass
        return preferred
    except PermissionError:
        from datetime import datetime

        alt = preferred.with_name(
            f"{preferred.stem}_{datetime.now():%H%M%S}{preferred.suffix}")
        if on_note is not None:
            on_note(f"{preferred.name} esta abierto en otro programa y no se puede "
                    f"sobrescribir; el PDF actualizado es {alt.name}. Cierra el viejo: "
                    f"su secuencia ya no coincide con el informe.")
        return alt


def write_pdf(cfg: Config, job: str, path: list[int], steps: list[Step], out_dir: Path,
              render_png: Path, facts: list[tuple[str, str]], on_note=None) -> Path:
    pdf = writable_target(out_dir / "instructions.pdf", on_note)
    c = pdfcanvas.Canvas(str(pdf), pagesize=A4)
    c.setTitle(f"String art - {job}")
    c.setAuthor("stringart")
    _cover(c, cfg, f"String art · {job}", render_png, facts)
    _how_to(c, cfg, path[0], steps[-1].cumulative_m if steps else 0.0)
    _template_pages(c, cfg)
    _sequence_pages(c, cfg, path, steps, cfg.export.block_size)
    c.save()
    return pdf


# ---------------------------------------------------------------------------
# Audio guiado
# ---------------------------------------------------------------------------


def _phrases(steps: list[Step], start: int, end: int, block: int) -> list[str]:
    out = [f"Bloque {start // block + 1}. Pasos {start + 1} a {end}."]
    out += [f"Paso {s.index}: clavo {s.to}." for s in steps[start:end]]
    return out


def _concat_wavs(parts: list[Path], pause_s: float, dest: Path) -> None:
    with wave.open(str(parts[0]), "rb") as first:
        params = first.getparams()
    silence = b"\x00" * int(params.framerate * pause_s) * params.sampwidth * params.nchannels
    with wave.open(str(dest), "wb") as out:
        out.setparams(params)
        for part in parts:
            with wave.open(str(part), "rb") as w:
                out.writeframes(w.readframes(w.getnframes()))
            out.writeframes(silence)


def pick_voice(engine, wanted: str | None, lang: str) -> tuple[str | None, bool]:
    """Elige una voz del sistema. Devuelve (id, si coincide con el idioma pedido)."""
    for voice in engine.getProperty("voices"):
        blob = f"{voice.id} {getattr(voice, 'name', '')} {getattr(voice, 'languages', '')}".lower()
        if wanted:
            if wanted.lower() in blob:
                return voice.id, True
        elif f"{lang}-" in blob or f"_{lang}-" in blob or "spanish" in blob:
            return voice.id, True
    return None, False


def write_audio(cfg: Config, steps: list[Step], out_dir: Path, progress=None,
                on_note=None) -> list[Path]:
    """Un fichero por bloque con la locucion de cada paso. Devuelve los ficheros creados."""
    engine_name = cfg.export.tts
    if engine_name == "none" or not steps:
        return []
    audio_dir = out_dir / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    block = cfg.export.block_size
    made: list[Path] = []

    if engine_name == "gtts":
        from gtts import gTTS

        for start in range(0, len(steps), block):
            end = min(start + block, len(steps))
            text = " ".join(_phrases(steps, start, end, block))
            dest = audio_dir / f"bloque_{start // block + 1:03d}.mp3"
            gTTS(text=text, lang=cfg.export.tts_lang, slow=False).save(str(dest))
            made.append(dest)
            if progress is not None:
                progress(end)
        return made

    import tempfile

    import pyttsx3

    engine = pyttsx3.init()
    engine.setProperty("rate", cfg.export.tts_rate)
    voice_id, matched = pick_voice(engine, cfg.export.tts_voice, cfg.export.tts_lang)
    if voice_id:
        engine.setProperty("voice", voice_id)
    if not matched and on_note is not None:
        on_note(f"no hay voz '{cfg.export.tts_lang}' instalada; se usa la del sistema. "
                "En Windows se anaden en Configuracion > Hora e idioma > Voz; "
                "como alternativa, export.tts=gtts (necesita internet, genera mp3).")

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        for start in range(0, len(steps), block):
            end = min(start + block, len(steps))
            parts = []
            for n, phrase in enumerate(_phrases(steps, start, end, block)):
                part = tmp_dir / f"p{n:04d}.wav"
                engine.save_to_file(phrase, str(part))
                parts.append(part)
            engine.runAndWait()
            parts = [p for p in parts if p.exists() and p.stat().st_size > 44]
            if not parts:
                raise RuntimeError("pyttsx3 no genero audio; prueba con export.tts=gtts")
            dest = audio_dir / f"bloque_{start // block + 1:03d}.wav"
            _concat_wavs(parts, cfg.export.tts_pause_s, dest)
            for p in parts:
                p.unlink(missing_ok=True)
            made.append(dest)
            if progress is not None:
                progress(end)
    return made
