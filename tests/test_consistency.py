"""Coherencia fisica: lo que se borda es lo que se simulo, y en la orientacion correcta.

Estos tests existen porque bordar 2500 lineas lleva horas: un error de espejo,
de numeracion o de secuencia se descubre cuando ya no hay vuelta atras.
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
from pathlib import Path

import cv2
import numpy as np
import pytest
from typer.testing import CliRunner

from stringart.cli import app
from stringart.config import Config
from stringart.export import nail_positions_paper
from stringart.geometry import (build_chord_cache, circle_mask, circular_distance,
                                nail_positions, thread_length_m)
from stringart.render import finish, render_lines
from stringart.solver import solve

NAILS = 80
WORK = 300


def _small() -> Config:
    return Config().override({"geometry.nails": NAILS, "geometry.work_px": WORK,
                              "geometry.min_gap": 6, "solver.checkpoint_every": 0,
                              "solver.max_lines": 400, "solver.min_gain": 0.0,
                              "prep.auto_face_weights": False, "render.dpi": 72,
                              "validation.baseline": False})


# ---------------------------------------------------------------------------
# Orientacion: imagen (y abajo) y papel (y arriba) deben coincidir
# ---------------------------------------------------------------------------


def test_los_clavos_cardinales_caen_donde_deben_en_imagen_y_en_papel() -> None:
    g = _small().geometry
    img = nail_positions(g)                  # pixeles, y hacia abajo
    paper = nail_positions_paper(g)          # mm, y hacia arriba
    c = g.center_px
    top, right, bottom, left = 0, NAILS // 4, NAILS // 2, 3 * NAILS // 4

    assert img[top][1] < c and abs(img[top][0] - c) < 1          # 12 en punto
    assert paper[top][1] > 0 and abs(paper[top][0]) < 1
    assert img[right][0] > c and abs(img[right][1] - c) < 1      # 3 en punto
    assert paper[right][0] > 0 and abs(paper[right][1]) < 1
    assert img[bottom][1] > c                                    # 6 en punto
    assert paper[bottom][1] < 0
    assert img[left][0] < c                                      # 9 en punto
    assert paper[left][0] < 0


def test_el_papel_es_la_imagen_sin_espejo() -> None:
    """Misma x, y invertida: un espejo horizontal cambiaria el signo de x."""
    g = _small().geometry
    img_mm = (nail_positions(g) - g.center_px) * g.mm_per_px
    paper = nail_positions_paper(g)
    assert np.allclose(paper[:, 0], img_mm[:, 0])
    assert np.allclose(paper[:, 1], -img_mm[:, 1])


def test_una_mancha_a_la_izquierda_se_borda_con_los_clavos_de_la_izquierda() -> None:
    cfg = _small()
    target = np.full((WORK, WORK), 255, np.uint8)
    target[:, : WORK // 2 - 20] = 30                 # oscuro solo a la izquierda
    mask = circle_mask(WORK)
    target[~mask] = 255
    weights = np.ones((WORK, WORK), np.float32)
    weights[~mask] = 0.0
    result = solve(cfg, target, weights, build_chord_cache(cfg, None))
    assert result.n_lines > 50

    used = np.array(result.path)
    img_x = nail_positions(cfg.geometry)[used][:, 0]
    paper_x = nail_positions_paper(cfg.geometry)[used][:, 0]
    frac_left_img = np.mean(img_x < cfg.geometry.center_px)
    assert frac_left_img > 0.7                       # el solver trabaja a la izquierda
    assert np.mean(paper_x < 0) == pytest.approx(frac_left_img)   # y el papel tambien


# ---------------------------------------------------------------------------
# Pipeline completo: ficheros de mesa == simulacion
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def job(tmp_path_factory) -> dict:
    root = tmp_path_factory.mktemp("job")
    size = 500
    rng = np.random.default_rng(3)
    img = np.clip(rng.normal(190, 25, (size, size)), 0, 255).astype(np.uint8)
    cv2.circle(img, (size // 2 - 60, size // 2 - 30), 90, 40, -1)       # "cabeza" oscura
    cv2.ellipse(img, (size // 2 + 70, size // 2 + 90), (110, 50), 20, 0, 360, 90, -1)
    photo = root / "foto.png"
    cv2.imwrite(str(photo), img)
    cfg_path = root / "cfg.yaml"
    _small().save(cfg_path)

    result = CliRunner().invoke(app, ["all", "-c", str(cfg_path), "-i", str(photo),
                                      "-j", "t", "-o", str(root / "out")])
    assert result.exit_code == 0, result.output
    return {"dir": root / "out" / "t", "photo": photo, "cfg": Config.load(cfg_path)}


def _path_txt(job_dir: Path) -> list[int]:
    return [int(t) for t in (job_dir / "sequence.txt").read_text(encoding="utf-8").split()]


def test_la_secuencia_exportada_es_la_que_se_resolvio(job) -> None:
    d = job["dir"]
    txt = _path_txt(d)
    assert txt == json.loads((d / "solve.json").read_text(encoding="utf-8"))["path"]
    assert txt == json.loads((d / "sequence.json").read_text(encoding="utf-8"))["path"]
    with (d / "sequence.csv").open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == len(txt) - 1
    for k, r in enumerate(rows):
        assert (int(r["paso"]), int(r["desde"]), int(r["hasta"])) == (k + 1, txt[k], txt[k + 1])


def test_la_secuencia_es_bordable(job) -> None:
    cfg, txt = job["cfg"], _path_txt(job["dir"])
    g = cfg.geometry
    assert txt[0] == cfg.solver.start_nail
    assert all(0 <= n < g.nails for n in txt)
    assert all(circular_distance(a, b, g.nails) >= g.min_gap for a, b in zip(txt, txt[1:]))
    assert all(a != b for a, b in zip(txt, txt[1:]))


def test_el_render_guardado_es_el_de_la_secuencia_exportada(job) -> None:
    cfg, d = job["cfg"], job["dir"]
    txt = _path_txt(d)
    full = finish(cfg, render_lines(cfg, list(zip(txt, txt[1:]))))
    saved = cv2.imread(str(d / f"render_{cfg.render.dpi}dpi.png"), cv2.IMREAD_GRAYSCALE)
    assert saved is not None and saved.shape == full.shape
    assert np.array_equal(saved, full)               # pixel a pixel, sin tolerancia


def test_los_hashes_y_los_metros_del_informe_son_los_de_la_pieza(job) -> None:
    cfg, d = job["cfg"], job["dir"]
    seq = json.loads((d / "sequence.json").read_text(encoding="utf-8"))
    assert seq["config_hash"] == Config.load(d / "config.yaml").hash == cfg.hash
    assert seq["image_hash"] == hashlib.sha256(job["photo"].read_bytes()).hexdigest()[:16]
    assert seq["total_m"] == pytest.approx(thread_length_m(cfg.geometry, _path_txt(d)), abs=0.01)
    report = json.loads((d / "report.json").read_text(encoding="utf-8"))
    assert report["lines"] == len(_path_txt(d)) - 1
    assert report["ok"] is True


def test_el_pdf_lleva_todos_los_pasos_en_orden(job) -> None:
    pdfium = pytest.importorskip("pypdfium2")
    d = job["dir"]
    txt = _path_txt(d)
    expected: list[int] = []
    for k in range(len(txt) - 1):
        expected += [k + 1, txt[k + 1]]              # (paso, clavo de destino)
    doc = pdfium.PdfDocument(str(d / "instructions.pdf"))
    numbers: list[int] = []
    for p in range(len(doc)):                        # solo las paginas de secuencia
        text = doc[p].get_textpage().get_text_range()
        if "Secuencia - pasos" in text:
            numbers += [int(t) for t in re.findall(r"\d+", text)]
    i = 0
    for n in numbers:
        if i < len(expected) and n == expected[i]:
            i += 1
    assert i == len(expected), f"solo {i // 2} de {len(txt) - 1} pasos en el PDF"


def test_las_etiquetas_de_la_plantilla_siguen_el_sentido_horario(job) -> None:
    """Las etiquetas 0, 10, 20... deben avanzar en sentido horario vistas de frente."""
    pdfium = pytest.importorskip("pypdfium2")
    cfg, d = job["cfg"], job["dir"]
    g, every = cfg.geometry, cfg.export.nail_label_every
    doc = pdfium.PdfDocument(str(d / "instructions.pdf"))
    page = doc[2]                                     # hoja superior: contiene el clavo 0
    tp = page.get_textpage()
    text = tp.get_text_range()
    pos: dict[int, tuple[float, float]] = {}
    for m in re.finditer(r"(?<![\d.])(\d{1,3})(?![\d.])", text):
        n = int(m.group(1))
        if n % every == 0 and n < g.nails and n not in pos:
            l, b, r, t = tp.get_charbox(m.start())   # caja del primer digito, y hacia arriba
            pos[n] = ((l + r) / 2, (b + t) / 2)
    labels = sorted(k for k in pos if k <= NAILS // 4)   # 0, 10, 20 -> cuarto derecho superior
    assert len(labels) >= 2
    xs = [pos[k][0] for k in labels]
    ys = [pos[k][1] for k in labels]
    assert xs == sorted(xs)                           # de 0 a N/4 se va hacia la derecha...
    assert ys == sorted(ys, reverse=True)             # ...y hacia abajo: sentido horario
