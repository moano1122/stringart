"""Recomendaciones de partida: calibradas con la pieza real y coherentes al escalar."""

from __future__ import annotations

import math

import pytest

from stringart.config import Config
from stringart.export import TILE_OVERLAP, template_tiles
from stringart.suggest import (COMMON_THREADS_MM, build_config, coverage_for_lines,
                               lines_for_coverage, min_gap_for, render_dpi_for, suggest)


def test_reproduce_la_pieza_de_referencia() -> None:
    """221 clavos / 350 mm / 0,15 mm y una densidad entre 1700 y 1800 lineas."""
    s = suggest(350)
    assert abs(s.nails - 221) <= 2
    assert s.thread_mm == 0.15
    assert 1700 <= s.lines <= 1800
    assert 0.8 <= s.coverage <= 0.9
    assert s.min_gap == 15


@pytest.mark.parametrize("d", [150, 250, 350, 500, 800, 1200])
def test_escala_con_el_diametro(d: float) -> None:
    s = suggest(d)
    assert s.thread_mm in COMMON_THREADS_MM
    assert 0.75 <= s.coverage <= 0.95                    # misma densidad visual a cualquier tamano
    assert s.meters_to_buy > s.meters > 0
    assert render_dpi_for(d) * d / 25.4 <= 6001          # el render nunca pasa de ~6000 px
    if 100 < s.nails < 400:                               # fuera de los limites de clavos
        assert s.spacing_mm == pytest.approx(5.0, abs=0.1)


def test_aros_mayores_piden_hilo_igual_o_mas_grueso() -> None:
    threads = [suggest(d).thread_mm for d in range(150, 1201, 50)]
    assert threads == sorted(threads)


def test_respeta_los_valores_del_usuario() -> None:
    s = suggest(350, nails=180, thread_mm=0.25)
    assert s.nails == 180 and s.thread_mm == 0.25
    assert s.lines < suggest(350).lines                  # hilo mas grueso: menos lineas


def test_cobertura_y_lineas_son_inversas() -> None:
    for d, t, c in ((350, 0.15, 0.85), (600, 0.25, 0.6), (200, 0.1, 1.2)):
        assert coverage_for_lines(d, t, lines_for_coverage(d, t, c)) == pytest.approx(c, rel=0.01)


def test_diametro_fuera_de_rango() -> None:
    with pytest.raises(ValueError):
        suggest(10)


@pytest.mark.parametrize("nails", [60, 100, 221, 300, 400, 600])
def test_build_config_es_valida_para_cualquier_numero_de_clavos(nails: int) -> None:
    cfg = build_config(400, nails, 0.18, 2000)
    assert cfg.geometry.nails == nails
    assert cfg.geometry.min_gap == min_gap_for(nails) <= nails // 2
    assert cfg.geometry.ring_outer_mm > cfg.geometry.ring_inner_mm == 400
    assert 600 <= cfg.geometry.work_px <= 1000
    assert cfg.solver.model == "optical" and cfg.prep.crop == "face"
    assert Config.model_validate(cfg.model_dump()).hash == cfg.hash


# ---------------------------------------------------------------------------
# Plantilla 1:1 repartida en hojas A3, para cualquier diametro
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("d, sheets", [(200, 1), (350, 2), (600, 6), (1000, 15)])
def test_la_plantilla_cubre_todos_los_clavos_y_sus_numeros(d: float, sheets: int) -> None:
    g = Config().override({"geometry.ring_inner_mm": d, "geometry.ring_outer_mm": d + 50,
                           "geometry.nails": suggest(d).nails}).geometry
    tiles = template_tiles(g)
    assert len(tiles) == sheets
    reach = d / 2 + 10 + 4                                # numero del clavo y su texto
    for k in range(g.nails):
        ang = 2 * math.pi * k / g.nails
        for r in (d / 2, reach):
            x, y = r * math.sin(ang), r * math.cos(ang)
            assert any(t.x0 <= x <= t.x0 + t.w and t.y0 <= y <= t.y0 + t.h for t in tiles), (k, r)


@pytest.mark.parametrize("d", [400, 600, 1000])
def test_las_hojas_vecinas_se_solapan(d: float) -> None:
    g = Config().override({"geometry.ring_inner_mm": d, "geometry.ring_outer_mm": d + 50}).geometry
    tiles = template_tiles(g)
    by_pos = {(t.row, t.col): t for t in tiles}
    for (r, c), t in by_pos.items():
        if (r, c + 1) in by_pos:
            assert t.x0 + t.w - by_pos[(r, c + 1)].x0 >= TILE_OVERLAP - 1e-6
        if (r + 1, c) in by_pos:
            assert by_pos[(r + 1, c)].y0 + t.h - t.y0 >= TILE_OVERLAP - 1e-6
