"""Geometria: clavos, cuerdas y rasterizado con grosor fisico."""

from __future__ import annotations

import numpy as np
import pytest

from stringart.config import Config, Geometry
from stringart.geometry import (build_chord_cache, chord_pairs, circle_mask, circular_distance,
                                expected_chord_count, nail_positions, nail_positions_mm,
                                rasterize_band, thread_length_m)


@pytest.fixture(scope="module")
def cfg() -> Config:
    return Config()


def test_nail_zero_arriba_y_sentido_horario(cfg: Config) -> None:
    pos = nail_positions(cfg.geometry)
    centre = cfg.geometry.center_px
    assert pos[0][0] == pytest.approx(centre)          # clavo 0 en el eje vertical
    assert pos[0][1] < centre                          # ...y arriba
    assert pos[1][0] > pos[0][0]                       # el siguiente va hacia la derecha
    n = cfg.geometry.nails
    assert pos[n // 2][1] > centre                     # el opuesto queda abajo


def test_todos_los_clavos_sobre_el_circulo(cfg: Config) -> None:
    pos = nail_positions(cfg.geometry)
    r = np.hypot(*(pos - cfg.geometry.center_px).T)
    assert np.allclose(r, cfg.geometry.radius_px)


def test_posiciones_en_mm_coherentes_con_el_aro(cfg: Config) -> None:
    mm = nail_positions_mm(cfg.geometry)
    assert np.allclose(np.hypot(mm[:, 0], mm[:, 1]), cfg.geometry.radius_mm)


def test_numero_de_cuerdas(cfg: Config) -> None:
    """221 clavos -> 24310 parejas, menos las de distancia circular < 15."""
    pairs = chord_pairs(cfg.geometry)
    n, gap = cfg.geometry.nails, cfg.geometry.min_gap
    assert len(pairs) == n * (n - 1) // 2 - n * (gap - 1)
    assert len(pairs) == expected_chord_count(cfg.geometry) == 21216
    d = circular_distance(pairs[:, 0], pairs[:, 1], n)
    assert d.min() >= gap


def test_min_gap_extremo_deja_sin_cuerdas() -> None:
    with pytest.raises(ValueError):
        Geometry(nails=40, min_gap=25)


@pytest.mark.parametrize("a,b", [(0, 110), (0, 60), (3, 97), (17, 200), (100, 160)])
def test_la_tinta_depositada_es_longitud_por_grosor(cfg: Config, a: int, b: int) -> None:
    """La banda integra la cobertura exacta: sum(cobertura) == longitud * grosor."""
    pos = nail_positions(cfg.geometry)
    width = cfg.thread.diameter_mm / cfg.geometry.mm_per_px
    idx, cov = rasterize_band(pos[a], pos[b], width, (cfg.geometry.work_px,) * 2)
    length = float(np.hypot(*(pos[a] - pos[b])))
    assert cov.sum() == pytest.approx(length * width, rel=0.01)
    assert cov.max() <= 1.0
    assert len(set(idx.tolist())) == len(idx)          # ningun pixel repetido


def test_la_banda_es_simetrica(cfg: Config) -> None:
    pos = nail_positions(cfg.geometry)
    width = cfg.thread.diameter_mm / cfg.geometry.mm_per_px
    shape = (cfg.geometry.work_px,) * 2
    i1, c1 = rasterize_band(pos[7], pos[130], width, shape)
    i2, c2 = rasterize_band(pos[130], pos[7], width, shape)
    order1, order2 = np.argsort(i1), np.argsort(i2)
    assert np.array_equal(i1[order1], i2[order2])
    assert np.allclose(c1[order1], c2[order2], atol=1e-6)


def test_la_banda_respeta_los_limites_de_la_imagen(cfg: Config) -> None:
    idx, _ = rasterize_band((-50.0, -50.0), (1200.0, 1200.0), 2.0, (1000, 1000))
    assert idx.min() >= 0 and idx.max() < 1000 * 1000


def test_cache_agrupada_por_clavo_es_consistente() -> None:
    cfg = Config().override({"geometry.nails": 60, "geometry.work_px": 300,
                             "geometry.min_gap": 6})
    cache = build_chord_cache(cfg, None)
    n, gap = cfg.geometry.nails, cfg.geometry.min_gap
    assert cache.n_chords == expected_chord_count(cfg.geometry)
    assert len(cache.partner) == 2 * cache.n_chords           # cada cuerda bajo sus dos extremos
    for k in (0, 13, n - 1):
        a, b = cache.nail_ptr[k], cache.nail_ptr[k + 1]
        assert b - a == n - 1 - 2 * (gap - 1)
        assert (circular_distance(cache.partner[a:b], k, n) >= gap).all()

    s1, s2 = cache.slot(4, 30), cache.slot(30, 4)
    assert cache.chord_id[s1] == cache.chord_id[s2]           # (i, j) == (j, i)
    assert cache.length[s1] == pytest.approx(cache.length[s2])
    i1, c1 = cache.pixels(s1)
    i2, c2 = cache.pixels(s2)
    assert np.array_equal(np.sort(i1), np.sort(i2))
    assert c1.sum() == pytest.approx(c2.sum(), rel=1e-5)
    assert cache.slot(0, 1) == -1                             # por debajo de min_gap


def test_cache_en_disco_reproduce_la_cache_en_memoria(tmp_path) -> None:
    cfg = Config().override({"geometry.nails": 40, "geometry.work_px": 200,
                             "geometry.min_gap": 5})
    fresh = build_chord_cache(cfg, tmp_path)
    assert list(tmp_path.glob("chords_*.npz"))
    reloaded = build_chord_cache(cfg, tmp_path)
    assert np.array_equal(fresh.idx, reloaded.idx)
    assert np.allclose(fresh.cov, reloaded.cov, atol=1e-3)
    assert np.array_equal(fresh.nail_ptr, reloaded.nail_ptr)


def test_mascara_circular() -> None:
    m = circle_mask(100)
    assert m[50, 50] and not m[0, 0]
    assert m.sum() == pytest.approx(np.pi * 50 ** 2, rel=0.02)


def test_la_longitud_de_hilo_incluye_la_vuelta_al_clavo(cfg: Config) -> None:
    g = cfg.geometry
    n = g.nails
    diam = thread_length_m(g, [0, n // 2])                  # una cuerda por el centro
    assert diam == pytest.approx((g.ring_inner_mm + np.pi * g.nail_diameter_mm / 2) / 1000, rel=1e-3)
    assert thread_length_m(g, [7]) == 0.0
    sin_clavo = g.model_copy(update={"nail_diameter_mm": 0.0})
    assert thread_length_m(sin_clavo, [0, n // 2]) == pytest.approx(g.ring_inner_mm / 1000, rel=1e-3)
