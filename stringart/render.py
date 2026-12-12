"""Simulacion fisica del resultado: hilo con grosor real y opacidad acumulativa.

La acumulacion es multiplicativa: la transmitancia de un pixel tras n pasadas
es prod(1 - a_i), implementada como densidad optica D = sum(-ln(1 - a_i)) y
luego I = 255 * exp(-D). Es el modelo correcto para hilo opaco superpuesto y
evita el falso "negro infinito" de un modelo aditivo.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .config import Config
from .geometry import ChordCache, circle_mask, nail_positions, rasterize_band
from .solver import MAX_ALPHA, density_to_image

ARCMIN_RAD = np.deg2rad(1.0 / 60.0)   # agudeza visual humana: ~1 minuto de arco
FWHM_TO_SIGMA = 1.0 / 2.3548


@dataclass(slots=True)
class RenderResult:
    full: np.ndarray                       # (S, S) uint8 a `dpi`
    views: dict[float, np.ndarray]         # distancia (m) -> imagen uint8 reducida
    size_px: int
    mm_per_px: float


def render_size(cfg: Config) -> int:
    return int(round(cfg.render.dpi * cfg.geometry.ring_inner_mm / 25.4))


def acuity_sigma_px(distance_m: float, mm_per_px: float) -> float:
    """Sigma del desenfoque equivalente a mirar la pieza desde `distance_m`."""
    fwhm_mm = 2.0 * (distance_m * 1000.0) * np.tan(ARCMIN_RAD / 2.0)
    return float(fwhm_mm * FWHM_TO_SIGMA / mm_per_px)


def render_lines(cfg: Config, lines, size_px: int | None = None,
                 progress=None) -> np.ndarray:
    """Densidad optica acumulada de la secuencia a la resolucion indicada."""
    size = size_px or render_size(cfg)
    geom = cfg.geometry.model_copy(update={"work_px": size})
    pos = nail_positions(geom)
    thread_px = cfg.thread.diameter_mm / geom.mm_per_px
    density = np.zeros(size * size, np.float32)
    opacity = cfg.thread.opacity

    for n, (i, j) in enumerate(lines, 1):
        idx, cov = rasterize_band(pos[i], pos[j], thread_px, (size, size))
        if idx.size:
            # los indices de una misma cuerda son unicos: el += es exacto
            density[idx] += -np.log1p(-np.minimum(opacity * cov, MAX_ALPHA))
        if progress is not None:
            progress(n)
    return density.reshape(size, size)


def finish(cfg: Config, density: np.ndarray) -> np.ndarray:
    size = density.shape[0]
    img = density_to_image(density).astype(np.float32)
    if cfg.render.paper_texture > 0:
        rng = np.random.default_rng(12345)
        noise = cv2.GaussianBlur(rng.standard_normal((size, size), dtype=np.float32), (0, 0), 1.5)
        img *= 1.0 + cfg.render.paper_texture * 0.05 * noise / (noise.std() or 1.0)
    img[~circle_mask(size)] = 255.0
    return np.clip(img + 0.5, 0, 255).astype(np.uint8)


def view_from(cfg: Config, full: np.ndarray, distance_m: float, mm_per_px: float) -> np.ndarray:
    """Como se ve la pieza a `distance_m`: desenfoque de acuidad + reduccion."""
    sigma = acuity_sigma_px(distance_m, mm_per_px)
    blurred = cv2.GaussianBlur(full.astype(np.float32), (0, 0), max(sigma, 1e-3))
    out = cv2.resize(blurred, (cfg.render.view_px,) * 2, interpolation=cv2.INTER_AREA)
    return np.clip(out + 0.5, 0, 255).astype(np.uint8)


def render_all(cfg: Config, lines, progress=None) -> RenderResult:
    size = render_size(cfg)
    mm_per_px = cfg.geometry.ring_inner_mm / size
    density = render_lines(cfg, lines, size, progress)
    full = finish(cfg, density)
    views = {d: view_from(cfg, full, d, mm_per_px) for d in cfg.render.view_distances_m}
    return RenderResult(full=full, views=views, size_px=size, mm_per_px=mm_per_px)


# ---------------------------------------------------------------------------
# Figuras de validacion visual
# ---------------------------------------------------------------------------


def compare_figure(target: np.ndarray, result: RenderResult, path: Path,
                   ssim_value: float | None = None) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    dists = sorted(result.views)
    near = result.views[dists[0]]
    size = near.shape[0]
    tgt = cv2.resize(target, (size, size), interpolation=cv2.INTER_AREA)
    diff = np.abs(tgt.astype(np.float32) - near.astype(np.float32))

    panels = [("objetivo", tgt, "gray"), *[(f"render a {d:g} m", result.views[d], "gray")
                                           for d in dists]]
    fig, axes = plt.subplots(1, len(panels) + 1, figsize=(4.2 * (len(panels) + 1), 4.6))
    for ax, (title, img, cmap) in zip(axes, panels):
        ax.imshow(img, cmap=cmap, vmin=0, vmax=255)
        ax.set_title(title, fontsize=11)
        ax.axis("off")
    im = axes[-1].imshow(diff, cmap="inferno", vmin=0, vmax=max(60.0, float(diff.max())))
    extra = "" if ssim_value is None else f"  (SSIM {ssim_value:.3f})"
    axes[-1].set_title(f"|diferencia| a {dists[0]:g} m{extra}", fontsize=11)
    axes[-1].axis("off")
    fig.colorbar(im, ax=axes[-1], fraction=0.046, shrink=0.85)
    fig.tight_layout()
    fig.savefig(path, dpi=130, facecolor="white")
    plt.close(fig)


def convergence_figure(history, path: Path, chosen: int | None = None,
                       knees: dict[int, int] | None = None) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if not history:
        return
    n = [h.lines for h in history]
    fig, ax1 = plt.subplots(figsize=(9, 5))
    ax1.plot(n, [h.mse for h in history], color="#c0392b", lw=2, label="MSE")
    ax1.set_xlabel("lineas")
    ax1.set_ylabel("MSE (vs objetivo)", color="#c0392b")
    ax1.tick_params(axis="y", labelcolor="#c0392b")
    ax1.grid(alpha=0.25)

    ax2 = ax1.twinx()
    ax2.plot(n, [h.ssim for h in history], color="#1f6f8b", lw=2, label="SSIM")
    ax2.set_ylabel("SSIM", color="#1f6f8b")
    ax2.tick_params(axis="y", labelcolor="#1f6f8b")
    if chosen:
        ax1.axvline(chosen, color="#555", ls="--", lw=1.2)
        ax1.annotate(f"{chosen} lineas", (chosen, ax1.get_ylim()[1]),
                     textcoords="offset points", xytext=(6, -14), fontsize=9, color="#555")
    for pct, n in sorted((knees or {}).items()):
        if 0 < n < (chosen or n + 1):
            ax1.axvline(n, color="#2a9d8f", ls=":", lw=1.1)
            ax1.annotate(f"{pct} % de la mejora", (n, ax1.get_ylim()[0]),
                         textcoords="offset points", xytext=(4, 6 + 12 * (pct == 95)),
                         fontsize=8, color="#2a9d8f", rotation=90, va="bottom")
    ax1.set_title("Convergencia del solver")
    fig.tight_layout()
    fig.savefig(path, dpi=130, facecolor="white")
    plt.close(fig)


def prep_report_figure(original: np.ndarray, target: np.ndarray, weights: np.ndarray,
                       path: Path, notes: list[str]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 4, figsize=(17, 4.8))
    axes[0].imshow(original, cmap="gray", vmin=0, vmax=255)
    axes[0].set_title("recorte original")
    axes[1].imshow(target, cmap="gray", vmin=0, vmax=255)
    axes[1].set_title("objetivo procesado")
    im = axes[2].imshow(weights, cmap="magma")
    axes[2].set_title("mapa de pesos")
    fig.colorbar(im, ax=axes[2], fraction=0.046, shrink=0.85)
    for ax in axes[:3]:
        ax.axis("off")
    inside = circle_mask(target.shape[0])
    axes[3].hist(target[inside].ravel(), bins=64, range=(0, 255), color="#333")
    axes[3].set_title("histograma (dentro del aro)")
    axes[3].set_xlabel("nivel")
    axes[3].grid(alpha=0.25)
    if notes:
        fig.text(0.01, 0.005, " | ".join(notes)[:220], fontsize=8, color="#555")
    fig.tight_layout()
    fig.savefig(path, dpi=130, facecolor="white")
    plt.close(fig)


def animation(cfg: Config, cache: ChordCache, lines, path: Path) -> bool:
    """Video del bordado progresivo a resolucion de trabajo. Devuelve False si no hay codec."""
    size = cfg.geometry.work_px
    out_px = min(900, size)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"),
                             cfg.render.animation_fps, (out_px, out_px), isColor=False)
    if not writer.isOpened():
        return False
    density = np.zeros(size * size, np.float32)
    opacity = cfg.thread.opacity
    for n, (i, j) in enumerate(lines, 1):
        slot = cache.slot(i, j)
        a, b = cache.px_ptr[slot], cache.px_ptr[slot + 1]
        density[cache.idx[a:b]] += -np.log1p(-np.minimum(opacity * cache.cov[a:b], MAX_ALPHA))
        if n % cfg.render.animation_every == 0 or n == len(lines):
            frame = density_to_image(density.reshape(size, size))
            writer.write(cv2.resize(frame, (out_px, out_px), interpolation=cv2.INTER_AREA))
    writer.release()
    return True
