"""Solver greedy con validacion continua y pasada opcional de mejora.

Hay dos modelos de deposito de tinta, seleccionables con `solver.model`:

`optical` (por defecto) - el mismo modelo multiplicativo que usa el render
fisico. El estado es la imagen simulada `I` (0..255); pasar un hilo por un
pixel hace `I *= (1 - a)`, con `a = opacidad * cobertura`. La puntuacion de una
cuerda es el descenso de `sum(w * (I - objetivo)^2)` que produce, cuyo gradiente
es `sum(w * (I - objetivo) * I * cobertura)`. Como el solver y el render
comparten modelo, el algoritmo sabe cuando una zona ya esta suficientemente
oscura y se detiene solo: no hay ningun parametro de oscuridad que calibrar.

`linear` - el modelo clasico del enunciado:

    residual = (255 - objetivo) * pesos
    score(l) = sum(residual sobre la cuerda) / longitud^len_pow
    residual -= line_darkness * cobertura        # acotado en -overshoot

Se conserva porque es el estandar de la literatura y permite barrer
`line_darkness`, pero su oscuridad por pasada no coincide con la fisica del
hilo salvo que se calibre a mano (ver README).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
from skimage.metrics import structural_similarity as ssim_fn

from .config import Config
from .geometry import ChordCache, circle_mask

MAX_ALPHA = 0.999  # evita log(0) y division por 0 en el modelo optico


@dataclass(slots=True)
class Checkpoint:
    lines: int
    mse: float
    ssim: float
    residual_frac: float
    meters: float


@dataclass(slots=True)
class SolveResult:
    path: list[int]
    stop_reason: str
    history: list[Checkpoint]
    sim: np.ndarray                        # (work_px, work_px) uint8 simulacion final
    meters: float
    refined: int = 0
    seconds: float = 0.0
    gains: list[float] = field(default_factory=list)

    def knee(self, pct: float) -> int:
        """Lineas necesarias para lograr `pct` % de toda la mejora conseguida.

        A mano cada linea cuesta unos 6,5 s; las ultimas centenas apenas
        cambian la pieza. Este es el dato para decidir donde parar.
        """
        if not self.gains:
            return 0
        cum = np.cumsum(np.maximum(self.gains, 0.0))
        if cum[-1] <= 0:
            return len(self.gains)
        return int(np.searchsorted(cum, cum[-1] * pct / 100.0) + 1)

    @property
    def lines(self) -> list[tuple[int, int]]:
        return [(self.path[i], self.path[i + 1]) for i in range(len(self.path) - 1)]

    @property
    def n_lines(self) -> int:
        return max(0, len(self.path) - 1)


def density_to_image(density: np.ndarray) -> np.ndarray:
    """Densidad optica -> imagen uint8 (modelo multiplicativo)."""
    return np.clip(255.0 * np.exp(-density) + 0.5, 0, 255).astype(np.uint8)


def metrics(sim: np.ndarray, target: np.ndarray, mask: np.ndarray) -> tuple[float, float]:
    diff = sim.astype(np.float32) - target.astype(np.float32)
    mse = float(np.mean(diff[mask] ** 2))
    return mse, float(ssim_fn(target, sim, data_range=255))


# ---------------------------------------------------------------------------
# Estados: encapsulan el modelo de tinta. Ambos exponen la misma interfaz.
# ---------------------------------------------------------------------------


class _State:
    """Interfaz comun: puntuar candidatas, aplicar/quitar cuerdas y simular."""

    cache: ChordCache

    def sums(self, a: int, b: int) -> np.ndarray:
        """Beneficio bruto de cada cuerda candidata del bloque [a, b)."""
        raise NotImplementedError

    def add(self, slot: int) -> float:
        """Aplica la cuerda y devuelve la reduccion de error conseguida."""
        raise NotImplementedError

    def remove(self, slot: int) -> None:
        raise NotImplementedError

    def add_deltas(self, a: int, b: int) -> np.ndarray:
        """Variacion de error (negativa = mejora) al anadir cada candidata."""
        raise NotImplementedError

    def exact_delta(self, slots: tuple[int, int]) -> float:
        """Variacion de error exacta al anadir dos cuerdas que pueden solaparse."""
        raise NotImplementedError

    def image(self) -> np.ndarray:
        raise NotImplementedError

    def residual_fraction(self) -> float:
        raise NotImplementedError


class _Optical(_State):
    def __init__(self, cfg: Config, target: np.ndarray, weights: np.ndarray,
                 cache: ChordCache):
        self.cache = cache
        self.alpha = cfg.thread.opacity
        self.size = cfg.geometry.work_px
        self.tgt = target.astype(np.float32).ravel()
        self.w = weights.astype(np.float32).ravel()
        self.I = np.full(self.tgt.shape, 255.0, np.float32)
        self.total = float(np.sum(self.w * (255.0 - self.tgt) ** 2)) or 1.0

    def _factor(self, slot: int) -> tuple[np.ndarray, np.ndarray]:
        a, b = self.cache.px_ptr[slot], self.cache.px_ptr[slot + 1]
        idx = self.cache.idx[a:b]
        return idx, 1.0 - np.minimum(self.alpha * self.cache.cov[a:b], MAX_ALPHA)

    def sums(self, a: int, b: int) -> np.ndarray:
        c = self.cache
        p0, p1 = c.px_ptr[a], c.px_ptr[b]
        idx, cov = c.idx[p0:p1], c.cov[p0:p1]
        Ii = self.I[idx]
        vals = (Ii - self.tgt[idx]) * self.w[idx] * Ii * cov
        return np.add.reduceat(vals, c.px_ptr[a:b] - p0)

    def add_deltas(self, a: int, b: int) -> np.ndarray:
        c = self.cache
        p0, p1 = c.px_ptr[a], c.px_ptr[b]
        idx, cov = c.idx[p0:p1], c.cov[p0:p1]
        f = 1.0 - np.minimum(self.alpha * cov, MAX_ALPHA)
        Ii, Ti = self.I[idx], self.tgt[idx]
        d = self.w[idx] * (Ii * Ii * (f * f - 1.0) - 2.0 * Ti * Ii * (f - 1.0))
        return np.add.reduceat(d, c.px_ptr[a:b] - p0)

    def add(self, slot: int) -> float:
        idx, f = self._factor(slot)
        old = self.I[idx]
        new = old * f
        self.I[idx] = new
        t, w = self.tgt[idx], self.w[idx]
        return float(np.sum(w * ((old - t) ** 2 - (new - t) ** 2)))

    def remove(self, slot: int) -> None:
        idx, f = self._factor(slot)
        self.I[idx] = np.minimum(self.I[idx] / f, 255.0)

    def exact_delta(self, slots: tuple[int, int]) -> float:
        c = self.cache
        idx = np.concatenate([c.idx[c.px_ptr[s]:c.px_ptr[s + 1]] for s in slots])
        cov = np.concatenate([c.cov[c.px_ptr[s]:c.px_ptr[s + 1]] for s in slots])
        f = 1.0 - np.minimum(self.alpha * cov, MAX_ALPHA)
        uniq, inv = np.unique(idx, return_inverse=True)
        prod = np.ones(len(uniq), np.float64)
        np.multiply.at(prod, inv, f)
        old = self.I[uniq].astype(np.float64)
        new = old * prod
        t, w = self.tgt[uniq], self.w[uniq]
        return float(np.sum(w * ((new - t) ** 2 - (old - t) ** 2)))

    def image(self) -> np.ndarray:
        return np.clip(self.I + 0.5, 0, 255).astype(np.uint8).reshape(self.size, self.size)

    def residual_fraction(self) -> float:
        gap = np.maximum(self.I - self.tgt, 0.0)
        return float(np.sum(self.w * gap * gap) / self.total)


class _Linear(_State):
    def __init__(self, cfg: Config, target: np.ndarray, weights: np.ndarray,
                 cache: ChordCache):
        self.cache = cache
        self.cfg = cfg
        self.size = cfg.geometry.work_px
        self.ld = cfg.thread.line_darkness
        self.alpha = cfg.thread.opacity
        self.overshoot = cfg.solver.overshoot
        base = ((255.0 - target.astype(np.float32)) * weights).astype(np.float32)
        self.res = base.ravel().copy()
        self.res_lin = base.ravel().copy()      # sin recorte: exacto e invertible
        self.total = float(base.sum()) or 1.0
        self.density = np.zeros(self.res.size, np.float32)

    def sums(self, a: int, b: int) -> np.ndarray:
        c = self.cache
        p0, p1 = c.px_ptr[a], c.px_ptr[b]
        vals = self.res[c.idx[p0:p1]] * c.cov[p0:p1]
        return np.add.reduceat(vals, c.px_ptr[a:b] - p0)

    def add_deltas(self, a: int, b: int) -> np.ndarray:
        """En el modelo lineal el error es sum(res_lin^2); delta exacto por cuerda."""
        c = self.cache
        p0, p1 = c.px_ptr[a], c.px_ptr[b]
        vals = self.res_lin[c.idx[p0:p1]] * c.cov[p0:p1]
        s = np.add.reduceat(vals, c.px_ptr[a:b] - p0)
        return -2.0 * self.ld * s + self.ld * self.ld * c.sqsum[a:b]

    def add(self, slot: int) -> float:
        c = self.cache
        a, b = c.px_ptr[slot], c.px_ptr[slot + 1]
        idx, cov = c.idx[a:b], c.cov[a:b]
        cur = self.res[idx]
        new = np.maximum(cur - self.ld * cov, -self.overshoot)
        self.res[idx] = new
        self.res_lin[idx] -= self.ld * cov
        self.density[idx] += -np.log1p(-np.minimum(self.alpha * cov, MAX_ALPHA))
        return float(np.sum(cur - new))

    def remove(self, slot: int) -> None:
        c = self.cache
        a, b = c.px_ptr[slot], c.px_ptr[slot + 1]
        idx, cov = c.idx[a:b], c.cov[a:b]
        self.res_lin[idx] += self.ld * cov
        self.res[idx] = np.minimum(self.res[idx] + self.ld * cov, self.res_lin[idx])
        self.density[idx] -= -np.log1p(-np.minimum(self.alpha * cov, MAX_ALPHA))

    def exact_delta(self, slots: tuple[int, int]) -> float:
        c = self.cache
        idx = np.concatenate([c.idx[c.px_ptr[s]:c.px_ptr[s + 1]] for s in slots])
        cov = np.concatenate([c.cov[c.px_ptr[s]:c.px_ptr[s + 1]] for s in slots])
        uniq, inv = np.unique(idx, return_inverse=True)
        acc = np.bincount(inv, weights=cov.astype(np.float64), minlength=len(uniq))
        before = self.res_lin[uniq].astype(np.float64)
        after = before - self.ld * acc
        return float(np.sum(after * after - before * before))

    def image(self) -> np.ndarray:
        return density_to_image(self.density.reshape(self.size, self.size))

    def residual_fraction(self) -> float:
        return float(np.sum(np.maximum(self.res, 0.0)) / self.total)


def make_state(cfg: Config, target, weights, cache) -> _State:
    if cfg.solver.model == "optical":
        return _Optical(cfg, target, weights, cache)
    return _Linear(cfg, target, weights, cache)


# ---------------------------------------------------------------------------
# Solver greedy
# ---------------------------------------------------------------------------


def solve(
    cfg: Config,
    target: np.ndarray,
    weights: np.ndarray,
    cache: ChordCache,
    on_step: Callable[[int, float, float], None] | None = None,
    checkpoint: Callable[[Checkpoint, np.ndarray], None] | None = None,
) -> SolveResult:
    t_start = time.perf_counter()
    s, g = cfg.solver, cfg.geometry
    mask = circle_mask(g.work_px)
    state = make_state(cfg, target, weights, cache)

    used = np.zeros(cache.n_chords, np.int16)
    lenpow = np.power(np.maximum(cache.length.astype(np.float64), 1.0), s.len_pow).astype(np.float32)
    pen_lut = np.power(1.0 - s.repeat_penalty, np.arange(s.max_reuse + 1)).astype(np.float32)

    path = [s.start_nail]
    gains: list[float] = []
    history: list[Checkpoint] = []
    meters = 0.0
    stop_reason = "max_lines"

    for _ in range(s.max_lines):
        a, b = int(cache.nail_ptr[path[-1]]), int(cache.nail_ptr[path[-1] + 1])
        sums = state.sums(a, b)
        cid = cache.chord_id[a:b]
        reuse = used[cid]
        score = sums / lenpow[a:b]
        score *= pen_lut[np.minimum(reuse, s.max_reuse)]
        score[reuse >= s.max_reuse] = -np.inf

        best = int(np.argmax(score))
        if not np.isfinite(score[best]) or sums[best] <= 0.0:
            stop_reason = "sin ganancia positiva disponible"
            break

        slot = a + best
        gains.append(state.add(slot))
        used[cache.chord_id[slot]] += 1
        meters += float(cache.length[slot]) * g.mm_per_px / 1000.0
        path.append(int(cache.partner[slot]))

        n = len(gains)
        if s.checkpoint_every and n % s.checkpoint_every == 0:
            sim = state.image()
            mse, val = metrics(sim, target, mask)
            cp = Checkpoint(n, mse, val, state.residual_fraction(), meters)
            history.append(cp)
            if checkpoint is not None:
                checkpoint(cp, sim)
        if on_step is not None:
            on_step(n, gains[-1], meters)

        w = s.gain_window
        if s.min_gain > 0 and n >= 2 * w:
            reference = float(np.mean(gains[:w]))
            recent = float(np.mean(gains[-w:]))
            if reference > 0 and recent < s.min_gain * reference:
                stop_reason = (f"ganancia marginal {recent / reference:.3%} < "
                               f"min_gain {s.min_gain:.1%}")
                break

    refined = 0
    if s.refine and len(path) > 3:
        refined = _refine(cfg, cache, state, path, used)
        meters = sum(float(cache.length[cache.slot(path[i], path[i + 1])])
                     for i in range(len(path) - 1)) * g.mm_per_px / 1000.0

    sim = state.image()
    if not history or history[-1].lines != len(path) - 1:
        mse, val = metrics(sim, target, mask)
        cp = Checkpoint(len(path) - 1, mse, val, state.residual_fraction(), meters)
        history.append(cp)
        if checkpoint is not None:
            checkpoint(cp, sim)

    return SolveResult(path=path, stop_reason=stop_reason, history=history, sim=sim,
                       meters=meters, refined=refined, gains=gains,
                       seconds=time.perf_counter() - t_start)


# ---------------------------------------------------------------------------
# Pasada de mejora: quitar-y-recolocar cada nodo del recorrido
# ---------------------------------------------------------------------------


def _refine(cfg: Config, cache: ChordCache, state: _State, path: list[int],
            used: np.ndarray, progress: Callable[[int], None] | None = None) -> int:
    """Para cada nodo interior prueba sustituirlo por cualquier otro clavo.

    Se evalua el candidato con el delta de error de cada cuerda por separado y
    se confirma el mejor con el calculo exacto sobre la union de sus pixeles,
    de modo que un cambio solo se acepta si baja el error de verdad.
    """
    s = cfg.solver
    n_nails = cache.nails
    changed = 0

    for _ in range(s.refine_passes):
        pass_changed = 0
        for t in range(1, len(path) - 1):
            u, m, v = path[t - 1], path[t], path[t + 1]
            for slot in (cache.slot(u, m), cache.slot(m, v)):
                state.remove(slot)
                used[cache.chord_id[slot]] -= 1

            au, bu = int(cache.nail_ptr[u]), int(cache.nail_ptr[u + 1])
            av, bv = int(cache.nail_ptr[v]), int(cache.nail_ptr[v + 1])
            du, dv = state.add_deltas(au, bu), state.add_deltas(av, bv)
            pu, pv = cache.partner[au:bu], cache.partner[av:bv]

            delta = np.full(n_nails, np.inf, np.float64)
            cost = np.full(n_nails, np.inf, np.float64)
            cost[pu] = du
            delta[pv] = dv
            delta += cost

            cid_u = np.full(n_nails, -1, np.int64)
            cid_v = np.full(n_nails, -1, np.int64)
            cid_u[pu] = cache.chord_id[au:bu]
            cid_v[pv] = cache.chord_id[av:bv]
            ok = (cid_u >= 0) & (cid_v >= 0)
            room = np.zeros(n_nails, bool)
            room[ok] = (used[cid_u[ok]] < s.max_reuse) & (used[cid_v[ok]] < s.max_reuse)
            same = ok & (cid_u == cid_v)
            room[same] = used[cid_u[same]] <= s.max_reuse - 2
            delta[~room] = np.inf

            top = [int(q) for q in np.argsort(delta)[: s.refine_top_k] if np.isfinite(delta[q])]
            if m not in top:
                top.append(m)
            exact = {q: state.exact_delta((cache.slot(u, q), cache.slot(q, v))) for q in top}
            best = min(exact, key=lambda q: exact[q])
            if best != m and exact[best] < exact[m] - 1e-6:
                pass_changed += 1
            else:
                best = m

            for slot in (cache.slot(u, best), cache.slot(best, v)):
                state.add(slot)
                used[cache.chord_id[slot]] += 1
            path[t] = best
            if progress is not None:
                progress(t)
        changed += pass_changed
        if pass_changed == 0:
            break
    return changed
