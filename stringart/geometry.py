"""Geometria del aro: posiciones de clavos, cuerdas y rasterizado antialiasing.

El rasterizador modela el hilo como una *banda* de anchura fisica constante
(diametro real del hilo convertido a pixeles) e integra analiticamente la
cobertura de cada pixel. Esto garantiza que la "tinta" total depositada sea
exactamente `longitud * anchura` px^2 a cualquier resolucion y angulo, que es
lo que permite que el render a 300 dpi y la simulacion de trabajo sean
fisicamente coherentes entre si.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .config import Config, Geometry

# ---------------------------------------------------------------------------
# Clavos y cuerdas
# ---------------------------------------------------------------------------


def nail_positions(g: Geometry) -> np.ndarray:
    """(N, 2) posiciones (x, y) de los clavos en pixeles de la imagen de trabajo.

    El clavo 0 esta arriba (12 en punto) y la numeracion avanza en sentido
    horario tal y como se ve la pieza colgada en la pared.
    """
    k = np.arange(g.nails, dtype=np.float64)
    theta = np.deg2rad(g.start_angle_deg) + 2.0 * np.pi * k / g.nails
    if not g.clockwise:
        theta = -theta
    x = g.center_px + g.radius_px * np.sin(theta)
    y = g.center_px - g.radius_px * np.cos(theta)
    return np.stack([x, y], axis=1)


def nail_positions_mm(g: Geometry) -> np.ndarray:
    """(N, 2) posiciones (x, y) en mm con origen en el centro del aro, y hacia abajo."""
    px = nail_positions(g)
    return (px - g.center_px) * g.mm_per_px


def thread_length_m(g: Geometry, path: list[int]) -> float:
    """Metros de hilo reales: cuerdas mas media vuelta alrededor de cada clavo.

    La cuerda se mide de centro a centro de clavo; el hilo ademas rodea cada
    clavo por fuera, que con 2700 pasadas y clavos de 1,5 mm son unos 6 m.
    """
    if len(path) < 2:
        return 0.0
    pos = nail_positions_mm(g)
    seq = np.asarray(path)
    chords = float(np.sum(np.hypot(*(pos[seq[1:]] - pos[seq[:-1]]).T)))
    wraps = (len(path) - 1) * np.pi * g.nail_diameter_mm / 2.0
    return (chords + wraps) / 1000.0


def circular_distance(i: np.ndarray | int, j: np.ndarray | int, n: int) -> np.ndarray:
    d = np.abs(np.asarray(i) - np.asarray(j))
    return np.minimum(d, n - d)


def chord_pairs(g: Geometry) -> np.ndarray:
    """(M, 2) pares (i, j) con i < j y distancia circular >= min_gap."""
    i, j = np.triu_indices(g.nails, k=1)
    keep = circular_distance(i, j, g.nails) >= g.min_gap
    return np.stack([i[keep], j[keep]], axis=1).astype(np.int32)


def expected_chord_count(g: Geometry) -> int:
    """Numero teorico de cuerdas: todas las parejas menos las demasiado cercanas."""
    n, gap = g.nails, g.min_gap
    i, j = np.triu_indices(n, k=1)
    return int(np.count_nonzero(circular_distance(i, j, n) >= gap))


# ---------------------------------------------------------------------------
# Rasterizado de una banda (hilo con grosor fisico) con antialiasing exacto
# ---------------------------------------------------------------------------


def rasterize_band(
    p0: tuple[float, float],
    p1: tuple[float, float],
    width_px: float,
    shape: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray]:
    """Cobertura por pixel de un segmento de anchura `width_px`.

    Devuelve (indices planos int32, cobertura float32 en 0..1). Cada pixel
    aparece como maximo una vez. La suma de coberturas es aprox.
    `longitud_px * width_px` (tinta fisica correcta).
    """
    h, w = shape
    x0, y0 = float(p0[0]), float(p0[1])
    x1, y1 = float(p1[0]), float(p1[1])
    dx, dy = x1 - x0, y1 - y0
    steep = abs(dy) > abs(dx)
    if steep:  # trabajamos siempre con el eje mayor horizontal
        x0, y0, x1, y1 = y0, x0, y1, x1
        dx, dy = dy, dx
    if x0 > x1:
        x0, x1, y0, y1 = x1, x0, y1, y0
        dx, dy = -dx, -dy
    if abs(dx) < 1e-9:
        return np.empty(0, np.int32), np.empty(0, np.float32)

    slope = dy / dx
    # Semi-altura de la banda medida sobre el eje menor.
    half = 0.5 * width_px * np.sqrt(1.0 + slope * slope)

    c0, c1 = int(np.ceil(x0 - 0.5)), int(np.floor(x1 + 0.5))
    limit = (w if not steep else h) - 1
    c0, c1 = max(c0, 0), min(c1, limit)
    if c1 < c0:
        return np.empty(0, np.int32), np.empty(0, np.float32)

    cols = np.arange(c0, c1 + 1, dtype=np.float64)
    center = y0 + (cols - x0) * slope            # posicion exacta del eje del hilo
    lo, hi = center - half, center + half
    base = np.floor(lo - 0.5).astype(np.int64)   # primera fila tocada
    k = int(np.ceil(2.0 * half + 1.0)) + 1       # filas por columna

    rows = base[:, None] + np.arange(k)[None, :]
    cov = np.minimum(hi[:, None], rows + 0.5) - np.maximum(lo[:, None], rows - 0.5)
    np.clip(cov, 0.0, 1.0, out=cov)

    col_grid = np.broadcast_to(cols.astype(np.int64)[:, None], rows.shape)
    rr, cc = (col_grid, rows) if steep else (rows, col_grid)

    ok = (cov > 0.0) & (rr >= 0) & (rr < h) & (cc >= 0) & (cc < w)
    idx = (rr[ok] * w + cc[ok]).astype(np.int32)
    return idx, cov[ok].astype(np.float32)


# ---------------------------------------------------------------------------
# Cache de cuerdas
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class ChordCache:
    """Cuerdas precalculadas, agrupadas por clavo de origen para vectorizar.

    Para el clavo k, sus cuerdas candidatas ocupan el rango
    `nail_ptr[k]:nail_ptr[k + 1]` de los arrays `partner`, `chord_id`,
    `length`, `sqsum` y `slot_ptr`. Los pixeles de la cuerda local `s` van de
    `px_ptr[s]` a `px_ptr[s + 1]` dentro de `idx`/`cov`.
    """

    nails: int
    work_px: int
    thread_px: float
    nail_ptr: np.ndarray     # (N+1,)   int64
    partner: np.ndarray      # (S,)     int32   clavo destino
    chord_id: np.ndarray     # (S,)     int32   id canonico de la cuerda
    length: np.ndarray       # (S,)     float32 longitud euclidea en px
    sqsum: np.ndarray        # (S,)     float32 suma de cobertura^2
    px_ptr: np.ndarray       # (S+1,)   int64
    idx: np.ndarray          # (P,)     int32
    cov: np.ndarray          # (P,)     float32
    pairs: np.ndarray        # (M, 2)   int32   cuerdas canonicas
    slot_of: np.ndarray      # (N, N)   int32   (i, j) -> slot local, -1 si invalida

    @property
    def n_chords(self) -> int:
        return int(self.pairs.shape[0])

    def slot(self, i: int, j: int) -> int:
        return int(self.slot_of[i, j])

    def pixels(self, slot: int) -> tuple[np.ndarray, np.ndarray]:
        a, b = self.px_ptr[slot], self.px_ptr[slot + 1]
        return self.idx[a:b], self.cov[a:b]


def _build_canonical(g: Geometry, thread_px: float) -> tuple[np.ndarray, list, list]:
    pairs = chord_pairs(g)
    pos = nail_positions(g)
    shape = (g.work_px, g.work_px)
    idx_list, cov_list = [], []
    for i, j in pairs:
        idx, cov = rasterize_band(pos[i], pos[j], thread_px, shape)
        idx_list.append(idx)
        cov_list.append(np.minimum(cov, 1.0))
    return pairs, idx_list, cov_list


def _cache_path(cfg: Config, cache_dir: Path) -> Path:
    return cache_dir / f"chords_{cfg.geometry_hash}.npz"


def build_chord_cache(cfg: Config, cache_dir: Path | None = None, progress=None) -> ChordCache:
    """Construye (o carga) la cache de cuerdas para la geometria dada."""
    g, thread_px = cfg.geometry, cfg.thread.diameter_mm / cfg.geometry.mm_per_px
    path = _cache_path(cfg, cache_dir) if cache_dir else None

    if path is not None and path.exists():
        data = np.load(path)
        pairs = data["pairs"]
        px_ptr = data["px_ptr"]
        idx_all, cov_all = data["idx"], data["cov"].astype(np.float32)
        idx_list = [idx_all[px_ptr[m]:px_ptr[m + 1]] for m in range(len(pairs))]
        cov_list = [cov_all[px_ptr[m]:px_ptr[m + 1]] for m in range(len(pairs))]
    else:
        pairs, idx_list, cov_list = _build_canonical(g, thread_px)
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            lens = np.array([len(a) for a in idx_list], dtype=np.int64)
            ptr = np.concatenate([[0], np.cumsum(lens)])
            np.savez_compressed(
                path,
                pairs=pairs,
                px_ptr=ptr,
                idx=np.concatenate(idx_list),
                cov=np.concatenate(cov_list).astype(np.float16),
            )
        if progress is not None:
            progress(len(pairs))

    return _group_by_nail(g, thread_px, pairs, idx_list, cov_list)


def _group_by_nail(g, thread_px, pairs, idx_list, cov_list) -> ChordCache:
    """Duplica cada cuerda bajo sus dos extremos para permitir busqueda vectorial."""
    n = g.nails
    pos = nail_positions(g)
    order_i = np.concatenate([pairs[:, 0], pairs[:, 1]])
    order_j = np.concatenate([pairs[:, 1], pairs[:, 0]])
    chord_id = np.concatenate([np.arange(len(pairs)), np.arange(len(pairs))]).astype(np.int32)
    order = np.lexsort((order_j, order_i))

    partner = order_j[order].astype(np.int32)
    owner = order_i[order]
    chord_id = chord_id[order]

    nail_ptr = np.searchsorted(owner, np.arange(n + 1)).astype(np.int64)

    lens = np.array([len(idx_list[c]) for c in chord_id], dtype=np.int64)
    px_ptr = np.concatenate([[0], np.cumsum(lens)]).astype(np.int64)
    idx = np.concatenate([idx_list[c] for c in chord_id]).astype(np.int32)
    cov = np.concatenate([cov_list[c] for c in chord_id]).astype(np.float32)

    d = pos[owner] - pos[partner]
    length = np.hypot(d[:, 0], d[:, 1]).astype(np.float32)
    sqsum = np.array(
        [float(np.dot(cov_list[c], cov_list[c])) for c in chord_id], dtype=np.float32
    )

    slot_of = np.full((n, n), -1, dtype=np.int32)
    slot_of[owner, partner] = np.arange(len(owner), dtype=np.int32)

    return ChordCache(
        nails=n,
        work_px=g.work_px,
        thread_px=thread_px,
        nail_ptr=nail_ptr,
        partner=partner,
        chord_id=chord_id,
        length=length,
        sqsum=sqsum,
        px_ptr=px_ptr,
        idx=idx,
        cov=cov,
        pairs=pairs,
        slot_of=slot_of,
    )


def circle_mask(size: int, radius: float | None = None) -> np.ndarray:
    """Mascara booleana del disco inscrito en una imagen cuadrada."""
    c = (size - 1) / 2.0
    r = size / 2.0 if radius is None else radius
    yy, xx = np.mgrid[0:size, 0:size]
    return ((xx - c) ** 2 + (yy - c) ** 2) <= r * r
