"""Validacion: las comprobaciones fallan cuando deben y el informe se escribe entero."""

from __future__ import annotations

import json

import numpy as np
import pytest

from stringart.config import Config
from stringart.geometry import thread_length_m
from stringart.prep import check_ready
from stringart.render import RenderResult
from stringart.validate import build_report, nail_usage, weighted_mse, write_report

SIZE = 200


class FakeResult:
    """Solucion minima con la interfaz que consume `build_report`."""

    def __init__(self, path: list[int]):
        self.path = path
        self.meters = 12.5
        self.stop_reason = "max_lines"
        self.refined = 0
        self.seconds = 1.0

    @property
    def lines(self) -> list[tuple[int, int]]:
        return [(self.path[i], self.path[i + 1]) for i in range(len(self.path) - 1)]


def _pieces(path: list[int], nails: int = 60, min_gap: int = 6):
    cfg = Config().override({"geometry.nails": nails, "geometry.work_px": SIZE,
                             "geometry.min_gap": min_gap})
    target = np.full((SIZE, SIZE), 200, np.uint8)
    weights = np.ones((SIZE, SIZE), np.float32)
    view = np.full((SIZE, SIZE), 210, np.uint8)
    render = RenderResult(full=view, views={1.0: view, 3.0: view},
                          size_px=SIZE, mm_per_px=cfg.geometry.mm_per_px)
    return cfg, target, weights, render


def _named(report, name: str):
    return next(c for c in report.checks if c.name.startswith(name))


def test_una_secuencia_valida_pasa_todas_las_comprobaciones() -> None:
    cfg, target, weights, render = _pieces([0, 20, 40, 10, 30, 50])
    report = build_report(cfg, "t", "hash", FakeResult([0, 20, 40, 10, 30, 50]),
                          render, target, weights)
    assert report.ok
    assert report.lines == 5
    real = thread_length_m(cfg.geometry, [0, 20, 40, 10, 30, 50])
    assert report.meters == pytest.approx(real, abs=0.01)     # no el dato del solver
    assert report.meters_with_margin == pytest.approx(real * 1.1, abs=0.02)


def test_falla_si_una_cuerda_incumple_min_gap() -> None:
    cfg, target, weights, render = _pieces([0, 2, 40])       # 0->2 esta por debajo de min_gap
    report = build_report(cfg, "t", "hash", FakeResult([0, 2, 40]), render, target, weights)
    assert not report.ok
    assert not _named(report, "sin saltos").ok


def test_falla_si_un_clavo_se_pasa_de_pasadas() -> None:
    cfg, target, weights, render = _pieces([0, 20, 0, 30, 0, 40])
    cfg = cfg.override({"validation.max_per_nail": 2})
    report = build_report(cfg, "t", "hash", FakeResult([0, 20, 0, 30, 0, 40]),
                          render, target, weights)
    assert not report.ok
    assert not _named(report, "ningun clavo").ok
    assert report.max_lines_per_nail == 3


def test_falla_si_se_reutiliza_una_cuerda_de_mas() -> None:
    cfg, target, weights, render = _pieces([0, 20, 0, 20, 0, 20])
    cfg = cfg.override({"solver.max_reuse": 2, "validation.max_per_nail": 99})
    report = build_report(cfg, "t", "hash", FakeResult([0, 20, 0, 20, 0, 20]),
                          render, target, weights)
    assert not report.ok
    assert not _named(report, "reuso").ok
    assert report.max_chord_reuse == 5


def test_falla_si_no_se_alcanza_el_ssim_minimo() -> None:
    cfg, target, weights, render = _pieces([0, 20, 40])
    cfg = cfg.override({"validation.min_ssim": 0.90})
    target = np.random.default_rng(0).integers(0, 255, target.shape, dtype=np.uint8)
    report = build_report(cfg, "t", "hash", FakeResult([0, 20, 40]), render, target, weights)
    assert report.ssim < 0.90
    assert not report.ok
    assert not _named(report, "SSIM").ok


def test_el_informe_se_escribe_en_md_y_json(tmp_path) -> None:
    cfg, target, weights, render = _pieces([0, 20, 40, 10])
    baseline = {"ssim": 0.20, "wmse": 900.0, "meters": 11.0, "lines": 3}
    report = build_report(cfg, "regalo", "hash", FakeResult([0, 20, 40, 10]),
                          render, target, weights, baseline)
    write_report(report, cfg, tmp_path)

    md = (tmp_path / "report.md").read_text(encoding="utf-8")
    assert "regalo" in md and "Comparacion con el baseline" in md
    assert "Comprobaciones" in md and "TODAS LAS COMPROBACIONES OK" in md

    data = json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))
    assert data["ok"] is True
    assert data["baseline"]["ssim"] == 0.20
    assert len(data["checks"]) == len(report.checks)


def test_pasadas_por_clavo() -> None:
    counts = nail_usage([0, 5, 0, 5, 9], nails=10)
    assert counts[0] == 2 and counts[5] == 2 and counts[9] == 1
    assert counts.sum() == 5


def test_mse_ponderado_usa_los_pesos() -> None:
    target = np.zeros((4, 4), np.uint8)
    sim = np.full((4, 4), 10, np.uint8)
    weights = np.zeros((4, 4), np.float32)
    weights[0, 0] = 1.0
    assert weighted_mse(sim, target, weights) == pytest.approx(100.0)


def test_check_ready_detecta_imagenes_no_aptas() -> None:
    ok = np.full((1200, 1200), 255, np.uint8)
    ok[600, 600] = 0
    assert check_ready(ok) == []

    problems = check_ready(np.full((800, 900), 255, np.uint8))
    assert any("cuadrada" in p for p in problems)
    assert any("resolucion" in p for p in problems)

    sucia = np.full((1200, 1200), 255, np.uint8)
    sucia[5, 5] = 0                                   # fuera del circulo
    assert any("fuera del circulo" in p for p in check_ready(sucia))
